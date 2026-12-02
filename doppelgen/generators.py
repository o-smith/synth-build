"""
This module contains classes to create synthetic populations.

The class IPF generator uses iterative proporional fitting.
"""

import logging
import random
import warnings
from collections.abc import Callable
from contextlib import suppress
from importlib import import_module
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from copulas.multivariate import GaussianMultivariate
from scipy.stats import pearsonr
from numpy import digitize
from sklearn.metrics import mutual_info_score

from doppelgen._ipfalgs import (
    IPFConvergenceError,
    _ipf,
    IPF_MARGIN_TOLERANCE,
    IPF_CELL_COUNT_TOLERANCE,
    IPF_MARGIN_COUNT_TOLERANCE,
)
from doppelgen._statfuncs import _compute_num_bins_freedman_diaconis
from doppelgen.base import Generator

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
SingleTableMetadata = None
CTGANSynthesizer = None


class IPFGenerator(Generator):
    """
    Derived class implementing IPF for synthetic data generation.
    """

    def __init__(
        self,
        targetdata: pd.DataFrame,
        data_type_info: dict,
        random_state: int | None = None,
    ) -> None:
        """
        Initialise the IPF generator object.
        """
        super().__init__(targetdata, data_type_info, random_state=random_state)

    def fit(
        self,
        max_bins: int = 5,
        *,
        prior_mass: float = 1.0,
        max_iters: int = 5000,
        tol: float = IPF_MARGIN_TOLERANCE,
        max_cells: int = 5_000_000,
        cell_tol: float = IPF_CELL_COUNT_TOLERANCE,
        margin_count_tol: float = IPF_MARGIN_COUNT_TOLERANCE,
    ) -> None:
        """Fit a synthetic joint distribution constrained by all pairwise margins."""
        self.contingency_table = None
        self.diagnostics = {"ipf_converged": False}
        if self.targetdata.isna().any().any():
            # LabelEncoder otherwise treats a missing unordered category as a level.
            raise ValueError("IPF input contains missing values")
        try:
            # Validate constants too: base-class reduction ignores missing values.
            binned, margins, table, diagnostics = _ipf(
                self.encoded_target_data,
                self.data_type_info,
                max_bins=max_bins,
                prior_mass=prior_mass,
                max_iters=max_iters,
                tol=tol,
                max_cells=max_cells,
                cell_tol=cell_tol,
                margin_count_tol=margin_count_tol,
            )
        except IPFConvergenceError as exc:
            self.diagnostics = exc.diagnostics
            raise
        self.discretization = binned
        self.bins = binned.bins
        self.marginals = margins
        self.shape = binned.shape
        self.contingency_table = table
        self.diagnostics = diagnostics

    def sample(self, num_points: int) -> pd.DataFrame:
        """Draw joint cells, then draw each numeric value within its own bin."""
        if not getattr(self, "diagnostics", {}).get("ipf_converged", False):
            raise RuntimeError("Fit a converged IPF model before sampling")
        if num_points < 0:
            raise ValueError("num_points must be nonnegative")
        flat = self.contingency_table.ravel()
        # Only unravel sampled cells; never construct a Cartesian list of indices.
        selected = self.rng.choice(flat.size, size=num_points, p=flat / flat.sum())
        coordinates = np.unravel_index(selected, self.shape)
        result = {}
        for axis, col in enumerate(self.discretization.columns):
            pools = self.discretization.pools[col]
            values = np.empty(num_points, dtype=self.encoded_target_data[col].dtype)
            for level in np.unique(coordinates[axis]):
                mask = coordinates[axis] == level
                values[mask] = self.rng.choice(pools[level], size=int(mask.sum()))
            result[col] = values
        return pd.DataFrame(result, columns=self.encoded_target_data.columns)


class GCGenerator(Generator):
    """
    Derived class implementing the Gaussian Copula method
    for synthetic data generation.
    """

    def __init__(
        self,
        targetdata: pd.DataFrame,
        data_type_info: dict,
        random_state: int | None = None,
    ) -> None:
        """
        Initialise the GCGenerator object.
        """
        super().__init__(targetdata, data_type_info, random_state=random_state)

    def fit(self) -> None:
        """
        Fit a multivariate Gaussian copula to the reduced data.

        If all columns are constant, no copula is needed.
        """
        if self.reduced_data.empty:
            # If all columns were constant, no copula fitting is needed.
            self.copula = None
            return

        # Step 1: Transform marginals to uniform using empirical CDF on reduced_data
        data_uniform = self.reduced_data.rank(method="max") / (
            len(self.reduced_data) + 1
        )

        # Step 2: Fit a Gaussian copula
        self.copula = GaussianMultivariate(random_state=self.random_state)
        self.copula.fit(data_uniform)

    def sample(self, num_points: int) -> pd.DataFrame:
        """
        Generate synthetic data points from the fitted Gaussian copula.

        If all columns were constant, just return a DataFrame with those constants.
        """
        # If all columns are constant, just return the constant values
        if self.copula is None:
            # All columns are constant
            samples = pd.DataFrame(index=range(num_points))
            for col, val in self.constant_columns.items():
                samples[col] = val
            return samples

        # Otherwise, sample from the copula
        synthetic_uniform_samples = self.copula.sample(num_points)

        # Reinsert any constant columns after generating from reduced_data
        reduced_cols = self.reduced_data.columns

        # Transform the uniform samples to original marginals for the reduced columns
        transformed_samples = np.zeros((num_points, len(reduced_cols)))
        for i, col in enumerate(reduced_cols):
            sorted_data = np.sort(self.reduced_data[col])
            cdf_values = synthetic_uniform_samples.iloc[:, i]
            # Use clip to avoid edge issues in percentile
            transformed_samples[:, i] = np.percentile(
                sorted_data, np.clip(cdf_values * 100, 0.001, 99.999)
            )

        # Convert to DataFrame
        synthetic_df = pd.DataFrame(transformed_samples, columns=reduced_cols)

        # Add back the constant columns
        for c_col, c_val in self.constant_columns.items():
            synthetic_df[c_col] = c_val

        # Reorder to match original column order
        all_columns = list(self.encoded_target_data.columns)
        synthetic_df = synthetic_df[all_columns]

        return synthetic_df


class VineGenerator(Generator):
    """
    Derived class implementing the Vine Copula method
    for synthetic data generation.
    """

    def __init__(
        self,
        targetdata: pd.DataFrame,
        data_type_info: dict,
        random_state: int | None = None,
    ) -> None:
        """
        Initialise the Vine generator object.
        """
        super().__init__(targetdata, data_type_info, random_state=random_state)
        self.copula = None

    def fit(self) -> None:
        """
        Fit a vine copula on the reduced dataset if non-constant variables exist.
        """
        # Try and seed the backend
        try:
            import pyvinecopulib as pv

            if self.random_state is not None:
                pv.set_seed(int(self.random_state))
        except Exception:
            pass

        # If all columns are constant, no fitting needed
        if self.reduced_data.empty:
            return

        # Transform data to uniform using the empirical distribution
        u = pv.to_pseudo_obs(self.reduced_data)

        # Fit the vine
        copula_family = [
            pv.BicopFamily.gumbel,
            pv.BicopFamily.gaussian,
            pv.BicopFamily.student,
            pv.BicopFamily.joe,
            pv.BicopFamily.clayton,
            pv.BicopFamily.frank,
        ]
        controls = pv.FitControlsVinecop(family_set=copula_family)
        self.copula = pv.Vinecop(u, controls=controls)

    def sample(self, num_points: int) -> pd.DataFrame:
        """
        Sample from the fitted vine copula and then add back the constant columns.
        If all columns were constant, just return a DataFrame of constants.
        """
        # If all columns are constant
        if self.reduced_data.empty:
            samples = pd.DataFrame(index=range(num_points))
            for col, val in self.constant_columns.items():
                samples[col] = val
            return samples

        # Otherwise, sample from the vine copula
        if self.random_state is None:
            synthetic_uniform_samples = self.copula.simulate(num_points)
        else:
            seed = int(self.rng.integers(0, np.iinfo(np.int32).max))
            synthetic_uniform_samples = self.copula.simulate(num_points, seeds=[seed])
        synthetic_uniform_samples_df = pd.DataFrame(
            synthetic_uniform_samples,
            columns=[f"a{i}" for i in range(synthetic_uniform_samples.shape[1])],
        )

        # Transform back to original marginals for the reduced columns
        reduced_cols = self.reduced_data.columns
        transformed_samples = np.zeros((num_points, len(reduced_cols)))
        for i, col in enumerate(reduced_cols):
            sorted_data = np.sort(self.reduced_data[col])
            cdf_values = synthetic_uniform_samples_df.iloc[:, i]
            transformed_samples[:, i] = np.percentile(
                sorted_data, np.clip(cdf_values * 100, 0.001, 99.999)
            )

        synthetic_df = pd.DataFrame(transformed_samples, columns=reduced_cols)

        # Add back constant columns
        for c_col, c_val in self.constant_columns.items():
            synthetic_df[c_col] = c_val

        # Reorder to match the original column order
        all_columns = list(self.encoded_target_data.columns)
        synthetic_df = synthetic_df[all_columns]

        return synthetic_df

    @property
    def vine_structure(self) -> str:
        """
        Get the tree structures of the vine copula.
        """
        if self.copula is not None:
            return self.copula.__str__()
        else:
            return "No vine structure (all columns constant or no fitting performed)."


class BayesianNetworkGenerator(Generator):
    """
    A synthetic data generator that constructs a Bayesian Network from
    a maximum spanning tree of the encoded variables (via correlation or
    mutual information), then orients edges to form a directed acyclic graph.

    This generator:
      - Bins continuous parents (using Freedman-Diaconis) to handle
        child conditioning for either continuous or categorical children.
      - Supports 'continuous' and 'categorical_unordered'/'categorical_ordered'
        variable types.
      - Avoids cycles by constructing and orienting an MST.
    """

    def __init__(
        self,
        targetdata: pd.DataFrame,
        data_type_info: dict[str, dict[str, Any]],
        method: str = "correlation",
        min_bins: int = 2,
        max_bins: int = 50,
        random_state: int | None = None,
    ) -> None:
        """
        Initialise the Bayesian network generator.

        Parameters
        ----------
        targetdata : pd.DataFrame
            Original dataset (real data) to model. This is automatically
            encoded by the base class into self.encoded_target_data.
        data_type_info : Dict[str, Dict[str, Any]]
            Dictionary specifying data types. Example:
               {'x': {'type':'continuous'}, 'y': {'type':'continuous'} }
        method : str, optional
            'correlation' or 'mutual_info' for MST edges, by default 'correlation'.
        min_bins : int, optional
            Minimum Freedman-Diaconis bin count, by default 2
        max_bins : int, optional
            Maximum Freedman-Diaconis bin count, by default 50
        """
        super().__init__(targetdata, data_type_info, random_state=random_state)
        self.method = method
        self.min_bins = min_bins
        self.max_bins = max_bins

        # self.constant_columns and self.reduced_data provided by base
        self.reduced_data = self.reduced_data.copy()

        # Data structures for BN
        self.G = None  # MST-based DAG
        self.data_stats = {}  # stats for each column
        self.parent_bins = {}  # Freedman-Diaconis bin edges for continuous parents
        self.conditional_ecdfs = {}  # for continuous children
        self.global_ecdfs = {}  # fallback ECDF if no matching parent combo
        self.cpt = {}  # for categorical children

    def fit(self) -> None:
        """
        Build a maximum spanning tree (MST) from the columns of self.reduced_data,
        then orient edges to form a DAG. Also build data stats & conditional
        distributions for each node.
        """
        # If everything is constant or empty, do nothing.
        if self.reduced_data.empty:
            return

        # Gather columns
        cols = self.reduced_data.columns.tolist()

        # Build complete (undirected) graph
        complete_graph = nx.Graph()
        complete_graph.add_nodes_from(cols)

        # Add edges using correlation or MI as edge weights
        for i, col1 in enumerate(cols):
            for j in range(i + 1, len(cols)):
                col2 = cols[j]
                weight = self._association(col1, col2)
                # If negligible weight, skip. Otherwise, add edge
                if weight > 1e-12:
                    complete_graph.add_edge(col1, col2, weight=weight)

        # Build maximum spanning tree
        mst = nx.maximum_spanning_tree(complete_graph)

        # Convert MST to a directed graph
        self.G = nx.DiGraph()
        self.G.add_nodes_from(mst.nodes())

        # Pick an arbitrary root (e.g., the first column)
        root = cols[0]
        visited = set([root])
        queue = [root]

        # BFS to orient edges
        while queue:
            parent = queue.pop(0)
            # Input-column order makes seeded sampling independent of hash randomisation.
            neighbors = [
                col for col in cols if col in mst[parent] and col not in visited
            ]
            for child in neighbors:
                self.G.add_edge(parent, child)
                visited.add(child)
                queue.append(child)

        # Build data stats for each node
        for node in self.G.nodes:
            self.data_stats[node] = self._get_data_stats(node)

        # For each continuous child, build conditional ECDFs
        for node in nx.topological_sort(self.G):
            parents = list(self.G.predecessors(node))
            if parents and (self.data_type_info[node]["type"] == "continuous"):
                self._build_conditional_ecdfs(node, parents)

    def sample(self, num_points: int) -> pd.DataFrame:
        """
        Generate synthetic samples (encoded numeric) from the fitted BN.
        The base class's generate_samples(...) will then decode them.

        Parameters
        ----------
        num_points : int
            The number of samples (rows) to generate.

        Returns
        -------
        pd.DataFrame
            A numeric DataFrame (encoded) of shape (num_points, n_columns).
            The base class will decode it into original categories if needed.
        """
        num_points = int(num_points)

        # If all columns are constant or no data
        if self.reduced_data.empty:
            samples = pd.DataFrame(index=range(num_points))
            for c, val in self.constant_columns.items():
                samples[c] = val
            return samples

        # We'll generate each column in topological order
        samples_dict = {}
        for node in nx.topological_sort(self.G):
            parents = list(self.G.predecessors(node))
            col_type = self.data_type_info[node]["type"]

            if not parents:
                # Root node
                if col_type == "continuous":
                    # Sample from global ECDF of node
                    vals = self.data_stats[node]["values"]
                    ecdf_func = self._get_ecdf(pd.Series(vals))
                    samples_dict[node] = self._sample_ecdf(ecdf_func, num_points)
                else:
                    # Categorical root
                    probs = self.data_stats[node]["probs"]
                    cats = self.data_stats[node]["categories"]
                    samples_dict[node] = self.rng.choice(cats, size=num_points, p=probs)
            else:
                # Child node
                if col_type == "continuous":
                    samples_dict[node] = self._sample_conditional_ecdf(
                        node, parents, samples_dict, num_points
                    )
                else:
                    samples_dict[node] = self._sample_categorical_child(
                        node, parents, samples_dict, num_points
                    )

        # Convert samples_dict -> DataFrame
        synth_df = pd.DataFrame(samples_dict)

        # Reinsert constant columns
        for ccol, cval in self.constant_columns.items():
            synth_df[ccol] = cval

        # Reorder to match the original encoded data
        all_cols = list(self.encoded_target_data.columns)
        synth_df = synth_df[all_cols]

        return synth_df

    def _association(self, col1: str, col2: str) -> float:
        """
        Compute an association measure between two columns (col1, col2):
          - If both continuous, returns abs(Pearson correlation).
          - Otherwise, returns mutual info (with binning for any continuous).
        """
        x = self.reduced_data[col1].dropna()
        y = self.reduced_data[col2].dropna()
        if len(x) < 2 or len(y) < 2:
            return 0.0

        type1 = self.data_type_info[col1]["type"]
        type2 = self.data_type_info[col2]["type"]
        if (
            type1 == "continuous"
            and type2 == "continuous"
            and self.method == "correlation"
        ):
            corr, _ = pearsonr(x, y)
            return abs(corr)
        else:
            # If 'mutual_info' or we have a mix of continuous/categorical
            # we do a quick MI approach:
            xx = self._discretize_for_mi(x, type1)
            yy = self._discretize_for_mi(y, type2)
            return mutual_info_score(xx, yy)

    def _discretize_for_mi(self, series: pd.Series, dtype: str) -> np.ndarray:
        """
        If continuous, Freedman-Diaconis bin the values.
        If categorical, assume they're already integer-coded (the base class
        encoding normally ensures numeric codes for categories).

        Returns integer-coded array suitable for mutual_info_score.
        """
        if dtype == "continuous":
            arr = series.dropna().values
            if len(arr) < 2:
                return np.array([], dtype=int)
            nbins = _compute_num_bins_freedman_diaconis(
                arr, self.min_bins, self.max_bins
            )
            edges = np.histogram_bin_edges(arr, bins=nbins)
            return digitize(arr, edges)
        else:
            return series.fillna(-1).astype(int).values

    def _get_data_stats(self, col: str) -> dict:
        """
        Gather relevant stats for a single encoded column:
          - If continuous, store sorted values for possible ECDF usage.
          - If categorical, store categories + probabilities.
        """
        series = self.reduced_data[col]
        dtype = self.data_type_info[col]["type"]
        if dtype == "continuous":
            vals = series.dropna().values
            return {"values": np.sort(vals)}
        else:
            # Categorical
            counts = series.value_counts(dropna=False, normalize=True).sort_index()
            return {"probs": counts.values, "categories": counts.index.tolist()}

    def _build_conditional_ecdfs(self, node: str, parents: list[str]) -> None:
        """
        For a continuous child node, bin any continuous parents using Freedman-Diaconis,
        group by parent combos, then store an ECDF of child values for each parent combo.
        """
        data = self.reduced_data[[node] + parents].dropna().copy()

        # Bin continuous parents
        for p in parents:
            if self.data_type_info[p]["type"] == "continuous":
                arr = data[p].dropna().values
                nbins = _compute_num_bins_freedman_diaconis(
                    arr, self.min_bins, self.max_bins
                )
                edges = np.histogram_bin_edges(arr, bins=nbins)
                self.parent_bins.setdefault(p, edges)

                # digitize => numpy array
                arr_digitized = digitize(data[p], edges) - 1

                # convert to Series so we can fill based on original index
                arr_series = pd.Series(arr_digitized, index=data[p].index)
                # wherever data[p] was NaN, we set -1
                arr_series[data[p].isna()] = -1
                data[p] = arr_series

        grouped = data.groupby(parents)
        ecdfs = {}
        for parent_key, group_df in grouped:
            child_vals = group_df[node].values
            if len(child_vals) >= 2:
                # Build an ECDF for these child values
                ecdf_func = self._get_ecdf(pd.Series(child_vals))
                ecdfs[parent_key] = ecdf_func

        self.conditional_ecdfs[node] = ecdfs
        # global fallback
        all_vals = self.data_stats[node]["values"]
        self.global_ecdfs[node] = self._get_ecdf(pd.Series(all_vals))

    def _sample_conditional_ecdf(
        self, node: str, parents: list[str], samples_dict: dict, n: int
    ) -> np.ndarray:
        """
        Sample a continuous child node given parent values that
        have already been generated.
        """
        cond_ecdfs = self.conditional_ecdfs[node]
        fallback_ecdf = self.global_ecdfs[node]
        out_vals = np.zeros(n, dtype=float)

        for i in range(n):
            pkey = []
            for p in parents:
                pval = samples_dict[p][i]
                # If parent is continuous, digitize it
                if self.data_type_info[p]["type"] == "continuous":
                    edges = self.parent_bins[p]
                    bin_idx = np.digitize([pval], edges)[0] - 1
                    pkey.append(bin_idx)
                else:
                    pkey.append(pval)

            pkey = tuple(pkey)
            ecdf = cond_ecdfs.get(pkey, fallback_ecdf)
            u = float(self.rng.random())
            out_vals[i] = ecdf(u)

        return out_vals

    def _sample_categorical_child(
        self, node: str, parents: list[str], samples_dict: dict, n: int
    ) -> np.ndarray:
        """
        Sample a categorical child node given parent values (already sampled).
        Builds/uses a conditional probability table (CPT).
        """
        if node not in self.cpt:
            self.cpt[node] = self._build_cpt(node, parents)

        stats = self.data_stats[node]
        cats = stats["categories"]
        out_vals = []

        for i in range(n):
            pkey = []
            for p in parents:
                pval = samples_dict[p][i]
                if self.data_type_info[p]["type"] == "continuous":
                    edges = self.parent_bins[p]
                    bin_idx = np.digitize([pval], edges)[0] - 1
                    pkey.append(bin_idx)
                else:
                    pkey.append(pval)

            pkey = tuple(pkey)
            probs = self.cpt[node].get(pkey)
            if probs is None:
                # fallback to marginal
                probs = stats["probs"]
            chosen_cat = cats[self.rng.choice(len(cats), p=probs)]
            out_vals.append(chosen_cat)

        return np.array(out_vals)

    def _build_cpt(self, node: str, parents: list[str]) -> dict:
        """
        Build a conditional probability table for a categorical node.
        """
        data = self.reduced_data[[node] + parents].dropna().copy()
        stats = self.data_stats[node]
        cats = stats["categories"]

        # Bin continuous parents
        for p in parents:
            if self.data_type_info[p]["type"] == "continuous":
                arr = data[p].dropna().values
                nbins = _compute_num_bins_freedman_diaconis(
                    arr, self.min_bins, self.max_bins
                )
                edges = np.histogram_bin_edges(arr, bins=nbins)
                self.parent_bins.setdefault(p, edges)

                # Digitize returns a numpy array; convert it back to Series for fillna
                dig = digitize(data[p], edges) - 1
                dig_series = pd.Series(dig, index=data[p].index)
                dig_series = dig_series.fillna(-1)
                data[p] = dig_series

        grouped = data.groupby(parents + [node]).size().unstack(fill_value=0)

        cpt_dict = {}
        for parent_key, row_counts in grouped.iterrows():
            total = row_counts.sum()
            if total > 0:
                # reorder to match 'cats'
                row_probs = [(row_counts.get(c, 0) / total) for c in cats]
                cpt_dict[parent_key] = np.array(row_probs)
            else:
                cpt_dict[parent_key] = stats["probs"]

        return cpt_dict

    def _get_ecdf(self, data: pd.Series) -> Callable[[float], float]:
        """
        Return an ECDF function ecdf(u) for u in [0,1].
        """
        vals = np.sort(data.dropna().values)
        n = len(vals)
        if n < 2:
            if n == 1:
                const_val = vals[0]
                return lambda u: const_val
            else:
                return lambda u: 0.0

        cdf_grid = np.linspace(0, 1, n, endpoint=True)

        def ecdf(u: float) -> float:
            if u <= 0:
                return vals[0]
            if u >= 1:
                return vals[-1]
            idx = np.searchsorted(cdf_grid, u, side="right") - 1
            idx = max(0, min(idx, n - 2))
            denom = cdf_grid[idx + 1] - cdf_grid[idx]
            if denom <= 0:
                return vals[idx]
            t = (u - cdf_grid[idx]) / denom
            return vals[idx] + t * (vals[idx + 1] - vals[idx])

        return ecdf

    def _sample_ecdf(self, ecdf_func, num_points: int) -> np.ndarray:
        """
        Draw num_points samples from an ECDF by generating uniform [0,1]
        and mapping via ecdf_func(u).
        """
        u = self.rng.random(num_points)
        return np.array([ecdf_func(val) for val in u])


class CTGANGenerator(Generator):
    """
    A synthetic data generator using SDV's CTGAN, specialized for tabular data.
    Inherits from the Generator base class, which handles encoding and decoding.
    """

    def __init__(
        self,
        targetdata: pd.DataFrame,
        data_type_info: dict,
        random_state: int | None = None,
        **ctgan_params,
    ) -> None:
        """
        Initialise the CTGAN generator.

        Parameters
        ----------
        targetdata : pd.DataFrame
            The real dataset (unencoded) used to fit the generator.
            The base class automatically encodes categorical columns into numeric form.
        data_type_info : dict
            Dictionary specifying data types for each column. For example:
                {
                    'col1': {'type': 'continuous'},
                    'col2': {'type': 'categorical_unordered'},
                    ...
                }
        ctgan_params : dict
            Additional parameters passed directly to SDV's CTGANSynthesizer initialiser.
            For example:
                {
                    'epochs': 300,
                    'batch_size': 64,
                    'generator_dim': (128, 128),
                    'discriminator_dim': (128, 128),
                    'verbose': True
                }
        """
        super().__init__(targetdata, data_type_info, random_state=random_state)

        # Store CTGAN hyperparameters
        self.ctgan_params = ctgan_params

        # Will hold the trained CTGAN model once fit
        self.model = None

    def _build_sdv_metadata(self):
        """
        Construct a SingleTableMetadata object from self.encoded_target_data
        and self.data_type_info, telling SDV which columns are numeric vs categorical.
        """
        global SingleTableMetadata
        if SingleTableMetadata is None:
            from sdv.metadata import SingleTableMetadata as _SingleTableMetadata

            SingleTableMetadata = _SingleTableMetadata

        # 1) Let SDV detect basic info
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(self.encoded_target_data)

        # 2) Override column sdtypes based on data_type_info
        #    Because we already have numeric codes for categorical columns,
        #    we instruct SDV to treat them as 'categorical' so it won't
        #    do extra numeric transforms.
        for col in self.encoded_target_data.columns:
            col_info = self.data_type_info.get(col, {})
            if col_info.get("type") in ["categorical_unordered", "categorical_ordered"]:
                # Mark as categorical in SDV
                metadata.update_column(col, sdtype="categorical")
            elif col_info.get("type") == "continuous":
                # Mark as numerical
                # (By default, SDV might already detect them as numeric,
                #  but we make it explicit. If your data might have integers only,
                #  you could do 'integer' but 'numerical' is fine.)
                metadata.update_column(col, sdtype="numerical")
            else:
                # If it doesn't match known types or you have other logic,
                # you could default to 'numerical' or raise a warning.
                pass

        return metadata

    def fit(self) -> None:
        """
        Fit the CTGAN model on the encoded target data.
        The base class has created `self.encoded_target_data`, which is numeric
        (with integer codes for categorical features).
        """
        if self.encoded_target_data.empty:
            # If the dataset is effectively empty (all constants or no data),
            # there's nothing to fit.
            return

        # Build the metadata object that tells SDV how to interpret each column
        metadata = self._build_sdv_metadata()

        # Create and train the CTGAN model with that metadata. SDV 1.18 does
        # not accept random_state in the constructor, and its internal CTGAN
        # object is only created during fit, so training is seeded through the
        # global numpy/torch RNGs and sampling is seeded after fit.
        global CTGANSynthesizer
        import torch

        if CTGANSynthesizer is None:
            from sdv.single_table import CTGANSynthesizer as _CTGANSynthesizer

            CTGANSynthesizer = _CTGANSynthesizer

        params = dict(self.ctgan_params)
        self.model = CTGANSynthesizer(metadata=metadata, **params)
        if self.random_state is not None:
            random.seed(int(self.random_state))
            np.random.seed(int(self.random_state))
            torch.manual_seed(int(self.random_state))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(self.random_state))
        # CTGAN otherwise starts a nested process pool for column transforms.
        # Keep that work in this fit's process so timeouts and shutdown remain bounded.
        from joblib import parallel_config

        with parallel_config(backend="sequential"):
            self.model.fit(self.encoded_target_data)
        if self.random_state is not None and hasattr(self.model, "_set_random_state"):
            with suppress(AttributeError):
                self.model._set_random_state(int(self.random_state))

    def sample(self, num_points: int) -> pd.DataFrame:
        """
        Generate synthetic data points (in encoded form) using the trained CTGAN model.

        Parameters
        ----------
        num_points : int
            Number of synthetic samples to generate.

        Returns
        -------
        pd.DataFrame
            A numeric-encoded DataFrame of shape (num_points, number_of_columns).
            The base class will decode it back to original categories if needed.
        """
        if self.model is None:
            # If fit() was never called or the dataset was empty
            # fallback to returning a DataFrame of constants if that applies,
            # or raise an error otherwise
            if self.encoded_target_data.empty:
                samples = pd.DataFrame(index=range(num_points))
                for col in self.encoded_target_data.columns:
                    unique_vals = self.encoded_target_data[col].dropna().unique()
                    val = unique_vals[0] if len(unique_vals) > 0 else 0
                    samples[col] = val
                return samples
            else:
                raise RuntimeError(
                    "CTGAN model was not fitted. Please call fit() first."
                )

        # Ask CTGAN to sample from the learned distribution
        from joblib import parallel_config

        with parallel_config(backend="sequential"):
            synth_df = self.model.sample(num_rows=num_points)

        # Because the base class expects a numeric-encoded DataFrame
        # (matching self.encoded_target_data columns),
        # we ensure the column order matches:
        return synth_df[self.encoded_target_data.columns]


class TransformerGenerator(Generator):
    """
    Freedman–Diaconis version:
      - For each continuous column, do Freedman–Diaconis binning => treat as a big categorical.
      - For each categorical column, use label encoding from the base class.
      - Then train a BERT-style masked autoencoder on these discrete tokens.
      - At sample time, for a continuous column, interpret the token as a bin index
        and sample a uniform float in that bin's edges.
    """

    def __init__(
        self,
        targetdata: pd.DataFrame,
        data_type_info: dict,
        min_bins=2,
        max_bins=100,
        mask_prob=0.15,
        d_model=128,
        nhead=4,
        num_layers=4,
        batch_size=64,
        epochs=50,
        lr=1e-3,
        dropout=0.1,
        verbose=True,
        random_state: int | None = None,
    ):
        super().__init__(targetdata, data_type_info, random_state=random_state)

        torch = import_module("torch")
        transformer_base = import_module("doppelgen._transformer_base")
        BinnedTabularDataset = transformer_base.BinnedTabularDataset
        BinnedTabTransformer = transformer_base.BinnedTabTransformer
        FDIBinner = transformer_base.FDIBinner

        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(self.random_state))

        self.min_bins = min_bins
        self.max_bins = max_bins
        self.mask_prob = mask_prob
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.dropout = dropout
        self.verbose = verbose

        # Identify which columns are truly categorical vs. continuous
        self.cat_cols = []
        self.cont_cols = []
        for col in self.encoded_target_data.columns:
            if data_type_info[col]["type"].startswith("categorical"):
                self.cat_cols.append(col)
            else:
                self.cont_cols.append(col)

        # Build a Freedman–Diaconis binner for each continuous column
        self.fdi_dict = {}  # col -> FDIBinner instance
        self.cont_vocab_sizes = {}  # col -> #bins

        # We'll create a copy to store bin indices for continuous columns
        self.binned_data = self.encoded_target_data.copy()

        for col in self.cont_cols:
            series = self.encoded_target_data[col]
            fdi = FDIBinner(min_bins=self.min_bins, max_bins=self.max_bins)
            edges = fdi.fit(series)  # Freedman–Diaconis edges
            self.fdi_dict[col] = fdi
            # vocab size = #bins = len(edges)-1
            self.cont_vocab_sizes[col] = len(edges) - 1

            # Digitize every value in this col
            bin_idxs = [fdi.digitize(val) for val in series.values]
            self.binned_data[col] = bin_idxs

        # Build a vocab size list for all columns (cat or cont)
        self.cols = self.binned_data.columns.tolist()
        self.vocab_sizes = []
        for col in self.cols:
            if col in self.cat_cols:
                vmax = int(self.binned_data[col].max(skipna=True))
                self.vocab_sizes.append(vmax + 1)  # 0..vmax => vocab = vmax+1
            else:
                # continuous => Freedman–Diaconis bins
                self.vocab_sizes.append(self.cont_vocab_sizes[col])

        # Build dataset
        self.dataset = BinnedTabularDataset(
            self.binned_data,
            data_type_info,
            binner_dict={col: self.fdi_dict[col].edges for col in self.cont_cols},
        )

        # Build the masked BERT-like model
        self.model = BinnedTabTransformer(
            vocab_sizes=self.vocab_sizes,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dropout=self.dropout,
            mask_token=-100,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self._torch_loader_generator = self._make_torch_generator()
        self._torch_mask_generator = self._make_torch_generator()
        self._torch_sample_generator = self._make_torch_generator(self.device)

        self.empty_ = len(self.binned_data) == 0
        self.trained = False

    def _make_torch_generator(self, device=None):
        if self.random_state is None:
            return None
        import torch

        try:
            gen = (
                torch.Generator(device=device)
                if device is not None
                else torch.Generator()
            )
        except (TypeError, RuntimeError):
            gen = torch.Generator()
        gen.manual_seed(int(self.random_state))
        return gen

    def fit(self) -> None:
        if self.empty_:
            return

        import torch
        import torch.nn as nn
        from torch import optim
        from torch.utils.data import DataLoader

        from doppelgen._transformer_base import binned_masked_collator

        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=lambda b: binned_masked_collator(
                b,
                mask_prob=self.mask_prob,
                mask_token=-100,
                generator=self._torch_mask_generator,
            ),
            generator=self._torch_loader_generator,
        )

        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        fork_devices = (
            [
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            ]
            if self.device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(
            devices=fork_devices, enabled=self.random_state is not None
        ):
            if self.random_state is not None:
                torch.manual_seed(int(self.random_state))

            for epoch in range(self.epochs):
                self.model.train()
                total_loss = 0.0

                for cat_in, cat_tgt, _ in loader:
                    cat_in = cat_in.to(self.device)
                    cat_tgt = cat_tgt.to(self.device)

                    optimizer.zero_grad()

                    # Forward pass: returns a list of (batch_size, vocab_size_i)
                    logits_list = self.model(cat_in)

                    # Initialise loss as a zero tensor (no in-place float), requires_grad=True
                    loss = torch.zeros(
                        (), dtype=torch.float, device=cat_in.device, requires_grad=True
                    )

                    for i, logits_i in enumerate(logits_list):
                        mask_idx = cat_in[:, i] == -100
                        if mask_idx.any():
                            ce_loss_i = criterion(
                                logits_i[mask_idx], cat_tgt[:, i][mask_idx]
                            )
                            # Accumulate the loss out-of-place (avoid in-place += on the float)
                            loss = loss + ce_loss_i

                    # If loss stayed zero, no masked tokens => skip backward
                    if loss.requires_grad and loss.item() != 0.0:
                        loss.backward()
                        optimizer.step()

                    total_loss += loss.detach().item()

                if self.verbose and (epoch + 1) % 10 == 0:
                    logger.info(
                        "Transformer epoch %d/%d, loss=%.4f",
                        epoch + 1,
                        self.epochs,
                        total_loss,
                    )

        self.trained = True

    def sample(self, num_points: int) -> pd.DataFrame:
        """
        Generate rows one at a time, randomly unmasking columns in an arbitrary order.
        For each continuous col => interpret the predicted token as a bin index,
        then sample a uniform float from that bin's edges.
        """
        if self.empty_:
            return pd.DataFrame()
        if not self.trained:
            raise RuntimeError("Model not fitted.")

        import torch

        self.model.eval()

        synthetic_rows = []
        with torch.no_grad():
            for _ in range(num_points):
                # shape (1, n_cols) all masked
                cat_in = torch.full(
                    (1, len(self.cols)), -100, dtype=torch.long, device=self.device
                )
                col_indices = self.rng.permutation(len(self.cols)).tolist()

                for idx in col_indices:
                    logits_list = self.model(cat_in)
                    logits_i = logits_list[idx][0]  # shape (vocab_size_i,)
                    probs = torch.softmax(logits_i, dim=-1)
                    chosen_token = torch.multinomial(
                        probs, 1, generator=self._torch_sample_generator
                    ).item()
                    cat_in[0, idx] = chosen_token

                final_tokens = cat_in.cpu().numpy()[0]
                synthetic_rows.append(final_tokens)

        arr = np.array(synthetic_rows, dtype=int)

        # Convert tokens back to numeric-coded data
        syn_df = pd.DataFrame(columns=self.cols)
        for i, col in enumerate(self.cols):
            if col in self.cont_cols:
                # Freedman–Diaconis bin index => float
                fdi = self.fdi_dict[col]
                bin_idxs = arr[:, i]
                floats = []
                for bidx in bin_idxs:
                    # sample a uniform float in that bin
                    val = fdi.sample_from_bin(bidx, rng=self.rng)
                    floats.append(val)
                syn_df[col] = floats
            else:
                # truly categorical => keep the int code
                syn_df[col] = arr[:, i]

        self.synthetic_samples_encoded = syn_df
        return self.synthetic_samples_encoded
