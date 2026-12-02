"""
Module containing the generator base class.
"""

import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics.pairwise import cosine_similarity

try:
    from joblib import Parallel, delayed

    _HAS_JOBLIB = True
except Exception:
    _HAS_JOBLIB = False
from ._plotting import plot_joint_distribution
from ._statfuncs import (
    _approximate_energy_distance,
    _compute_moments_for_all_columns,
    _compute_tail_movements,
    _decoder,
    _encoder,
    _energy_distance,
)

warnings.filterwarnings("ignore")


class Generator(ABC):
    """
    Abstract base class for synthetic data generators.
    """

    def __init__(
        self,
        targetdata: pd.DataFrame,
        data_type_info: dict,
        random_state: int | None = None,
    ) -> None:
        """
        Initialise the generator with target data.

        Input
        -----
        targetdata: pd.DataFrame
            DataFrame containing the real data to be emulated.
        """
        self.targetdata = targetdata

        # Determine which columns are continuous and categorical
        self.categorical_cols = self.targetdata.select_dtypes(
            include=["object", "category"]
        ).columns
        self.continuous_cols = list(
            set(self.targetdata.columns) - set(self.categorical_cols)
        )

        # Numerically encode any categorical data and keep the
        # encodings so that we can decode later
        ed, encodings = _encoder(targetdata, data_type_info)
        self.encoded_target_data = ed
        self.encodings = encodings
        self.data_type_info = data_type_info

        # Reproducibility
        self.random_state = int(random_state) if random_state is not None else None
        self.rng = np.random.default_rng(self.random_state)

        # Seed torch only if it has already been imported by a torch-backed method.
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                if self.random_state is not None:
                    torch.manual_seed(self.random_state)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(self.random_state)
            except Exception:
                pass

        # Identify and store constant columns
        self._split_constant_columns()

    def set_random_state(self, random_state: int | None) -> None:
        """Reset the RNG seed (and torch if already loaded)."""
        self.random_state = int(random_state) if random_state is not None else None
        self.rng = np.random.default_rng(self.random_state)
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                torch.manual_seed(self.random_state)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(self.random_state)
            except Exception:
                pass

    def _split_constant_columns(self) -> None:
        """
        Detect columns with a single unique (non-NaN) value in the encoded data.
        Expose:
          - self.constant_columns: {col -> value}
          - self.reduced_data: encoded df without constant columns
        """
        self.constant_columns = {}
        for col in self.encoded_target_data.columns:
            uniq = self.encoded_target_data[col].dropna().unique()
            if len(uniq) == 1:
                self.constant_columns[col] = uniq[0] if len(uniq) > 0 else np.nan
        self.reduced_data = self.encoded_target_data.drop(
            columns=list(self.constant_columns.keys()), errors="ignore"
        )

    @abstractmethod
    def fit(self) -> None:
        """
        Abstract method to fit the synthetic generation model.
        """
        pass

    @abstractmethod
    def sample(self, num_points: int) -> pd.DataFrame:
        """
        Abstract method to generate synthetic data points.
        Must be implemented by subclasses.
        """
        pass

    def generate_samples(self, num_points: int) -> pd.DataFrame:
        """
        Wrapper method that calls the sample method and sets the result
        to self.synthetic_samples and self.synthetic_samples_encoded

        Input
        -----
        num_points: int
            The number of synthetic data points to generate.

        Output
        ------
        A pandas DataFrame containing the samples.
        """
        self.synthetic_samples_encoded = self.sample(num_points)
        self.synthetic_samples = _decoder(
            self.synthetic_samples_encoded, self.encodings
        )
        return self.synthetic_samples

    def similarityscores(self, batch_size: int | None = None) -> np.ndarray:
        """
        Compute cosine similarities between synthetic data and real data.
        Uses a vectorised implementation; optionally streams in batches
        to avoid a huge (n_syn x n_real) allocation.

        Output
        ------
        Numpy array containing cosine similarities. The ijth element of the
        matrix is the similarity between the ith synthetic data record and
        the jth real data record.
        """
        # Make sure encoded synthetic samples are present
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            )

        # Generate the cosine similarity matrix
        X = self.synthetic_samples_encoded.to_numpy()
        Y = self.encoded_target_data.to_numpy()
        if batch_size is None or batch_size >= len(X):
            return cosine_similarity(X, Y)

        # stream over synthetic rows to cap memory
        sims = []
        for start in range(0, len(X), batch_size):
            stop = min(start + batch_size, len(X))
            sims.append(cosine_similarity(X[start:stop], Y))
        return np.vstack(sims)

    def ks_scores(self, n_jobs: int = -1) -> tuple[dict, float]:
        """
        Compute Kolmogorov-Smirnov p-value scores for synthetic vs target marginals.

        Outputs
        -------
        Tuple:
            - A dictionary where keys are column names and values are dictionaries
            containing the KS test p-value ("pvalue") and the KS statistic ("statistic") for each column.
            - The mean of the KS statistics across all columns, representing an overall summary of marginal discrepancy.
        """
        # Make sure encoded synthetic samples are present
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            )

        # Compute the dictionary of ks scores
        cols = [
            c
            for c in self.synthetic_samples_encoded.columns
            if c in self.encoded_target_data.columns
        ]

        def _ks(col):
            d1 = self.synthetic_samples_encoded[col].dropna()
            d2 = self.encoded_target_data[col].dropna()
            res = ks_2samp(d1, d2)
            return col, {"pvalue": res.pvalue, "statistic": res.statistic}

        if _HAS_JOBLIB and (n_jobs != 1) and len(cols) > 1:
            pairs = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_ks)(c) for c in cols
            )
        else:
            pairs = [_ks(c) for c in cols]

        scores = {k: v for k, v in pairs}
        Ds = [v["statistic"] for _, v in pairs]
        return scores, float(np.mean(Ds)) if Ds else 0.0

    def target_covariance(self) -> pd.DataFrame:
        """
        Compute the covariance matrix of the target data.

        Output
        ------
        Covariance matrix as a pandas DataFrame.
        """
        return self.encoded_target_data.cov()

    def synthetic_covariance(self) -> pd.DataFrame:
        """
        Compute the covariance matrix of the synthetic data.

        Output
        ------
        Covariance matrix as a pandas DataFrame.
        """
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            )
        return self.synthetic_samples_encoded.cov()

    def covariance_difference(self) -> pd.DataFrame:
        """
        Compute the difference between correlation matrices of target and synthetic data.

        Output
        ------
        DataFrame representing the correlation difference matrix.
        """
        try:
            return self.target_covariance() - self.synthetic_covariance()
        except AttributeError as e:
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            ) from e

    def target_correlation(self) -> pd.DataFrame:
        """
        Compute the correlation matrix of the target data after removing constant columns.

        If a column in the target data has zero variance, it is removed prior to computing
        correlation to avoid NaN values.

        Returns
        -------
        pd.DataFrame
            The correlation matrix for the non-constant target variables.
        """
        # Identify columns with zero variance
        stds = self.encoded_target_data.std()
        non_constant_cols = stds[stds > 0].index

        # Compute correlation only for non-constant columns
        return self.encoded_target_data[non_constant_cols].corr()

    def synthetic_correlation(self) -> pd.DataFrame:
        """
        Compute the correlation matrix of the synthetic data after removing constant columns.

        If a column in the synthetic data has zero variance, it is removed prior to computing
        correlation to avoid NaN values.

        Returns
        -------
        pd.DataFrame
            The correlation matrix for the non-constant synthetic variables.
        """
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            )

        # Identify columns with zero variance in synthetic data
        stds_syn = self.synthetic_samples_encoded.std()
        non_constant_cols_syn = stds_syn[stds_syn > 0].index

        return self.synthetic_samples_encoded[non_constant_cols_syn].corr()

    def correlation_difference(self) -> pd.DataFrame:
        """
        Compute the difference between correlation matrices of target and synthetic data.

        Output
        ------
        DataFrame representing the correlation difference matrix.
        """
        try:
            return self.target_correlation() - self.synthetic_correlation()
        except AttributeError as e:
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            ) from e

    def correlation_difference_frobenius_norm(self) -> float:
        """
        Compute the Frobenius norm of the difference between the correlation matrices
        of target and synthetic data, excluding any constant columns.

        This method identifies and excludes columns that have zero variance in either
        target or synthetic datasets before calculating the difference in correlation
        matrices. This avoids NaN values that would arise from computing correlations
        involving constant variables.

        Returns
        -------
        float
            The Frobenius norm of the difference between the two correlation matrices.
        """
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            )

        # Identify columns that are non-constant in both target and synthetic
        stds_target = self.encoded_target_data.std()
        stds_synthetic = self.synthetic_samples_encoded.std()

        non_constant_target = stds_target[stds_target > 0].index
        non_constant_synthetic = stds_synthetic[stds_synthetic > 0].index
        common_non_constant = non_constant_target.intersection(non_constant_synthetic)

        # If there are no common non-constant columns, return 0.0 (no difference)
        if len(common_non_constant) == 0:
            return 0.0

        R_target = self.encoded_target_data[common_non_constant].corr()
        R_synthetic = self.synthetic_samples_encoded[common_non_constant].corr()

        delta_R = R_target - R_synthetic
        return np.linalg.norm(delta_R.to_numpy(), "fro")

    def target_tail_movements(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the upper tail and lower tail movement matrices
        of the target data.

        Output
        ------
        - Upper tail movement matrix as a numpy array.
        - Lower tail movement matrix as a numpy array.
        """
        upper, lower = _compute_tail_movements(self.encoded_target_data, quantile=0.95)
        return upper, lower

    def synthetic_tail_movements(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the upper tail and lower tail movement matrices
        of the synthetic data.

        Output
        ------
        - Upper tail movement matrix as a numpy array.
        - Lower tail movement matrix as a numpy array.
        """
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            )
        upper, lower = _compute_tail_movements(
            self.synthetic_samples_encoded, quantile=0.95
        )
        return upper, lower

    def tail_movement_difference(self) -> tuple[float, float]:
        """
        Compute the difference between tail movement matrices of target and synthetic data,
        measured in the infinity norm.

        Output
        ------
        - Infinity norm difference of the upper tail matrices.
        - Infinity norm difference of the lower tail matrices.
        """
        upper_tail_target, lower_tail_target = self.target_tail_movements()
        try:
            upper_tail_synth, lower_tail_synth = self.synthetic_tail_movements()
        except AttributeError as e:
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            ) from e

        # Compute the infinity norm of the descrepancy
        upper_inf = np.linalg.norm(upper_tail_target - upper_tail_synth, np.inf)
        lower_inf = np.linalg.norm(lower_tail_target - lower_tail_synth, np.inf)
        return upper_inf, lower_inf

    def energy_distance(self) -> float:
        """
        Compute the energy distance between the real and synthetic samples.

        Output
        ------
        Float: energy distance
        """
        if len(self.synthetic_samples_encoded) < 1000:
            d2 = _energy_distance(
                self.encoded_target_data.to_numpy(),
                self.synthetic_samples_encoded.to_numpy(),
            )
        else:
            d2 = _approximate_energy_distance(
                self.encoded_target_data.to_numpy(),
                self.synthetic_samples_encoded.to_numpy(),
                random_state=self.random_state,
            )
        return d2

    def moments_comparison(self) -> pd.DataFrame:
        """
        Compute and compare the first four statistical moments (mean, variance, skewness, kurtosis)
        of the real and synthetic data for each column.

        This method calculates the first four moments—mean, variance, skewness, and kurtosis—for
        each column in both the real and synthetic datasets. It then returns a DataFrame that
        juxtaposes the moments of the real data with those of the synthetic data, allowing for
        an easy comparison.

        Returns
        -------
        pd.DataFrame
            A DataFrame summarizing and comparing the first four moments of each column
            in both the real and synthetic datasets. The columns in the returned DataFrame
            are labeled to indicate whether they correspond to real or synthetic data.

        Raises
        ------
        AttributeError
            If synthetic samples have not yet been generated, this error is raised to
            indicate that the synthetic data is not available for comparison. Ensure
            that the `sample()` method has been called prior to invoking this method.
        """
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample() first."
            )

        # Compute moments for real and synthetic data
        real_moments_df = _compute_moments_for_all_columns(self.encoded_target_data)
        synthetic_moments_df = _compute_moments_for_all_columns(
            self.synthetic_samples_encoded
        )

        # Merge the DataFrames to compare moments
        moments_comparison_df = pd.concat(
            [
                real_moments_df.add_suffix(" (Real)"),
                synthetic_moments_df.add_suffix(" (Synthetic)"),
            ],
            axis=1,
        )
        return moments_comparison_df

    def _plot(
        self, data: pd.DataFrame, columns: list, title: str, colour: str, **kwargs
    ) -> None:
        """
        Private helper function to plot the data using the specified columns and settings.
        """
        if len(columns) == 0:
            columns = data.columns
        if len(columns) != 2:
            raise ValueError(
                "You must specify exactly two columns for joint distribution plotting."
            )
        plot_joint_distribution(
            data,
            columns[0],
            columns[1],
            title=title,
            colour=colour,
            data_type_info=self.data_type_info,
            **kwargs,
        )

    def plot_real(
        self, columns: list | None = None, colour: str = "b", **kwargs
    ) -> None:
        """
        Plot the joint distribution of the real data using the specified columns.

        Parameters
        ----------
        columns : list, optional
            A list of two column names from the real data to plot.
            If not specified, the method will default to plotting all columns.
            If more than two columns are provided, an exception is raised.
        colour : str, optional
            The color used for the scatter plot and histograms. Default is "b" (blue).

        Returns
        -------
        None
            This method plots the joint distribution of the specified columns from
            the real data. The plot includes scatter plots, KDE contours, and marginal histograms.

        Raises
        ------
        ValueError
            If more than two columns are provided, an exception is raised.
        """
        if columns is None:
            columns = []

        title = kwargs.pop("title", "Real Data")
        self._plot(self.targetdata, columns, title=title, colour=colour, **kwargs)

    def plot_synthetic(
        self, columns: list | None = None, colour: str = "orange", **kwargs
    ) -> None:
        """
        Plot the joint distribution of the synthetic data using the specified columns.

        Parameters
        ----------
        columns : list, optional
            A list of two column names from the synthetic data to plot.
            If not specified, the method will default to plotting all columns.
            If more than two columns are provided, an exception is raised.
        colour : str, optional
            The color used for the scatter plot and histograms. Default is "orange".

        Returns
        -------
        None
            This method plots the joint distribution of the specified columns from
            the synthetic data. The plot includes scatter plots, KDE contours, and marginal histograms.

        Raises
        ------
        ValueError
            If more than two columns are provided, an exception is raised.

        AttributeError
            If synthetic samples have not been generated, this error is raised
            to indicate that the synthetic data is not available for plotting.
        """
        if not hasattr(self, "synthetic_samples"):
            raise AttributeError(
                "Synthetic samples have not been generated. Please call the sampling method first."
            )
        if columns is None:
            columns = []

        title = kwargs.pop("title", "Synthetic Data")
        self._plot(self.synthetic_samples, columns, title=title, colour=colour, **kwargs)

    def _apply_transform(
        self, s: pd.Series, transform: str | Callable, eps: float = 1e-12
    ) -> pd.Series:
        """
        Apply a named or callable transform to a numeric Series.
        Supported names: 'identity', 'exp', 'pow10', 'abs', 'relu', 'square',
        'shift_min', 'clip_nonneg'
        """
        if callable(transform):
            out = transform(s)
            return pd.to_numeric(out, errors="coerce")
        name = str(transform).lower()
        if name == "identity":
            out = s
        elif name == "exp":
            out = np.exp(s)
        elif name == "pow10":
            out = np.power(10.0, s)
        elif name == "abs":
            out = s.abs()
        elif name == "relu":
            out = s.clip(lower=0.0)
        elif name == "square":
            out = s * s
        elif name == "shift_min":
            mn = float(np.nanmin(s.values))
            out = s - mn + eps
        elif name == "clip_nonneg":
            out = s.clip(lower=0.0)
        else:
            raise ValueError(f"Unknown transform '{transform}'.")
        return pd.to_numeric(out, errors="coerce")

    def energy_product_metric(
        self,
        area_col: str,
        intensity_col: str,
        *,
        area_transform: str | Callable = "identity",
        intensity_transform: str | Callable = "identity",
        tail_q: float = 0.95,
        peak_q: float = 0.995,
        eps: float = 1e-12,
    ) -> dict:
        """
        Compute metrics for the product S = A * I between (encoded) real vs synthetic samples.

        Parameters
        ----------
        area_col : str
            Column name for "area-like" variable (e.g., floor area).
        intensity_col : str
            Column name for "intensity-like" variable (e.g., EUI, CO2/m^2).
        area_transform, intensity_transform : str | callable
            Optional transforms applied before multiplying. Common choices:
              - 'exp' for logged columns (log-area -> area, log-intensity -> intensity)
              - 'abs' for synthetic testbeds with signed means to avoid cancellation
              - 'identity' if already in physical units
        tail_q : float
            Quantile threshold for tail-ratio diagnostic (default 0.95).
        peak_q : float
            High quantile for "peak" relative error (default 0.995).
        eps : float
            Small stabiliser to avoid division by zero.

        Returns
        -------
        dict
            {
              'ks_product': float,
              'rel_total_error': float,
              'signed_rel_total_error': float,
              'tail_ratio': float,
              'tail_sum_ratio': float,
              'tail_signed_rel_error': float,
              'tail_share_diff': float,
              'peak_rel_error_q': float,   # relative error at peak_q quantile
              'q_used': float,             # echoes peak_q
              'tail_q_used': float
            }
        """
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample()/generate_samples() first."
            )

        # Fetch series
        rA = self.encoded_target_data[area_col]
        rI = self.encoded_target_data[intensity_col]
        sA = self.synthetic_samples_encoded[area_col]
        sI = self.synthetic_samples_encoded[intensity_col]

        # Apply transforms
        rA_t = self._apply_transform(rA, area_transform)
        rI_t = self._apply_transform(rI, intensity_transform)
        sA_t = self._apply_transform(sA, area_transform)
        sI_t = self._apply_transform(sI, intensity_transform)

        # Products
        S_real = (rA_t * rI_t).dropna().values
        S_syn = (sA_t * sI_t).dropna().values
        if len(S_real) == 0 or len(S_syn) == 0:
            return dict(
                ks_product=np.nan,
                rel_total_error=np.nan,
                signed_rel_total_error=np.nan,
                tail_ratio=np.nan,
                tail_sum_ratio=np.nan,
                tail_signed_rel_error=np.nan,
                tail_share_diff=np.nan,
                peak_rel_error_q=np.nan,
                q_used=peak_q,
                tail_q_used=tail_q,
            )

        # KS on distributions of A*I
        ks = ks_2samp(S_real, S_syn).statistic

        # Relative total error
        total_real = float(np.sum(S_real))
        total_syn = float(np.sum(S_syn))
        signed_rel_total = (total_syn - total_real) / (abs(total_real) + eps)
        rel_total = abs(signed_rel_total)

        # Tail-ratio at tail_q (using REAL threshold)
        thr = float(np.quantile(S_real, tail_q))
        p_real = float(np.mean(S_real > thr) + eps)
        p_syn = float(np.mean(S_syn > thr) + eps)
        tail_ratio = p_syn / p_real
        real_tail = S_real[S_real > thr]
        syn_tail = S_syn[S_syn > thr]
        real_tail_sum = float(np.sum(real_tail))
        syn_tail_sum = float(np.sum(syn_tail))
        tail_sum_ratio = syn_tail_sum / (real_tail_sum + eps)
        tail_signed_rel_error = (syn_tail_sum - real_tail_sum) / (
            abs(real_tail_sum) + eps
        )
        real_tail_share = real_tail_sum / (abs(total_real) + eps)
        syn_tail_share = syn_tail_sum / (abs(total_syn) + eps)
        tail_share_diff = syn_tail_share - real_tail_share

        # Peak quantile relative error
        q_real = float(np.quantile(S_real, peak_q))
        q_syn = float(np.quantile(S_syn, peak_q))
        peak_rel_err = (q_syn - q_real) / (abs(q_real) + eps)

        return dict(
            ks_product=float(ks),
            rel_total_error=float(rel_total),
            signed_rel_total_error=float(signed_rel_total),
            tail_ratio=float(tail_ratio),
            tail_sum_ratio=float(tail_sum_ratio),
            tail_signed_rel_error=float(tail_signed_rel_error),
            tail_share_diff=float(tail_share_diff),
            peak_rel_error_q=float(peak_rel_err),
            q_used=float(peak_q),
            tail_q_used=float(tail_q),
        )

    def column_sum_metric(
        self,
        col: str,
        *,
        transform: str | Callable = "identity",
        tail_q: float = 0.95,
        peak_q: float = 0.995,
        eps: float = 1e-12,
    ) -> dict:
        """
        Summation-focused diagnostic for a single (possibly heavy-tailed) column.
        Returns relative total error and tail-share discrepancies.
        """
        if not hasattr(self, "synthetic_samples_encoded"):
            raise AttributeError(
                "Synthetic samples have not yet been generated. Please call sample()/generate_samples() first."
            )

        r = (
            self._apply_transform(self.encoded_target_data[col], transform)
            .dropna()
            .values
        )
        s = (
            self._apply_transform(self.synthetic_samples_encoded[col], transform)
            .dropna()
            .values
        )
        if len(r) == 0 or len(s) == 0:
            return dict(
                ks=np.nan,
                rel_total_error=np.nan,
                signed_rel_total_error=np.nan,
                tail_sum_ratio=np.nan,
                tail_signed_rel_error=np.nan,
                tail_share_diff=np.nan,
                peak_rel_error_q=np.nan,
                peak_q_used=peak_q,
                q_used=tail_q,
            )

        ks = ks_2samp(r, s).statistic
        R = float(np.sum(r))
        S = float(np.sum(s))
        signed_rel_total = (S - R) / (abs(R) + eps)
        rel_total = abs(signed_rel_total)

        thr = float(np.quantile(r, tail_q))
        r_top = r[r > thr]
        s_top = s[s > thr]
        r_top_sum = float(r_top.sum())
        s_top_sum = float(s_top.sum())
        tail_sum_ratio = s_top_sum / (r_top_sum + eps)
        tail_signed_rel_error = (s_top_sum - r_top_sum) / (abs(r_top_sum) + eps)

        r_share = r_top_sum / (abs(R) + eps)
        s_share = s_top_sum / (abs(S) + eps)
        tail_share_diff = s_share - r_share
        peak_rel_error_q = (float(np.quantile(s, peak_q)) - float(np.quantile(r, peak_q))) / (
            abs(float(np.quantile(r, peak_q))) + eps
        )

        return dict(
            ks=float(ks),
            rel_total_error=float(rel_total),
            signed_rel_total_error=float(signed_rel_total),
            tail_sum_ratio=float(tail_sum_ratio),
            tail_signed_rel_error=float(tail_signed_rel_error),
            tail_share_diff=float(tail_share_diff),
            peak_rel_error_q=float(peak_rel_error_q),
            peak_q_used=float(peak_q),
            q_used=float(tail_q),
        )
