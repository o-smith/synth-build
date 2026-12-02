"""
Module containing some useful statistical functions:

    _encoder:
        A function to take a mixed catagorical-numerical dataframe
        encode it to be purely numerical.

    _decoder:
        A function to decode data back to catagorical.

    _compute_higher_moments:
        Function to compute the first four moments of the distribution
        of a numerical pandas series.

    _compute_moments_for_all_columns:
        Function to compute the first four moments for each column
        in a dataframe and return the results in another dataframe.

    _upper_tail_movement:
        A function to compute the upper tail movement between the
        columns of (a numerically encoded) dataframe.
"""

from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.preprocessing import LabelEncoder


def _freedman_diaconis_binwidth(data: np.ndarray) -> float:
    """
    Compute bin width using the Freedman-Diaconis rule:
        bin_width = 2 * IQR / n^(1/3),
    where IQR = Q3 - Q1.

    Parameters
    ----------
    data : np.ndarray
        Input data for which to compute the bin width.

    Returns
    -------
    float
        The computed bin width. If the IQR is zero or there
        are too few data points, a fallback of 1.0 is used.
    """
    data = data[~np.isnan(data)]
    n = len(data)
    if n < 2:
        return 1.0
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1
    bin_width = 2.0 * iqr / (n ** (1.0 / 3.0))
    if bin_width <= 0:
        bin_width = 1.0
    return bin_width


def _compute_num_bins_freedman_diaconis(
    data: np.ndarray, min_bins: int = 2, max_bins: int = 50
) -> int:
    """
    Determine the number of bins using the Freedman-Diaconis rule,
    then clamp the result to be between `min_bins` and `max_bins`.

    Parameters
    ----------
    data : np.ndarray
        The data for which to compute the number of bins.
    min_bins : int, optional
        Minimum allowable number of bins, by default 2
    max_bins : int, optional
        Maximum allowable number of bins, by default 50

    Returns
    -------
    int
        The chosen number of bins within the specified bounds.
    """
    data = data[~np.isnan(data)]
    if len(data) < 2:
        return 1

    data_min, data_max = np.min(data), np.max(data)
    data_range = data_max - data_min
    if data_range <= 0:
        # All values are identical
        return 1

    bin_width = _freedman_diaconis_binwidth(data)
    if bin_width <= 0:
        return 1

    num_bins = int(np.ceil(data_range / bin_width))
    num_bins = max(min_bins, min(num_bins, max_bins))
    return num_bins


def _encoder(data: pd.DataFrame, data_type_info: dict) -> tuple[pd.DataFrame, dict]:
    """
    Encode categorical columns in the data using label encoding for unordered categories
    and custom ordinal encoding for ordered categories.

    :param data: The input data to encode.
    :type data: pd.DataFrame
    :param data_type_info: Dictionary specifying the data type and encoding requirements for each column.
        - For continuous variables: {'type': 'continuous'}
        - For unordered categorical variables: {'type': 'categorical_unordered'}
        - For ordered categorical variables: {'type': 'categorical_ordered', 'order': [list of categories in order]}
    :type data_type_info: dict
    :return:
        A tuple containing:
            - encoded_data: The encoded DataFrame.
            - encodings: A dictionary with encodings for each categorical column.
    :rtype: Tuple[pd.DataFrame, dict]
    """
    df = data.copy()
    encodings = {}

    for col in df.columns:
        col_info = data_type_info.get(col)
        if not col_info:
            raise ValueError(f"Column '{col}' is missing in data_type_info.")

        col_type = col_info["type"]

        if col_type == "continuous":
            continue  # No encoding needed for continuous variables

        elif col_type == "categorical_ordered":
            # Use custom ordinal encoding based on the specified order
            if "order" not in col_info:
                raise ValueError(
                    f"Order not specified for ordered categorical column '{col}'."
                )
            category_order = col_info["order"]
            encoding_map = {
                category: idx for idx, category in enumerate(category_order)
            }
            df[col] = df[col].map(encoding_map)
            encodings[col] = {"type": "ordinal", "mapping": encoding_map}

        elif col_type == "categorical_unordered":
            # Use label encoding for unordered categories
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encodings[col] = {"type": "label", "encoder": le}

        else:
            raise ValueError(f"Unknown type '{col_type}' for column '{col}'.")

    return df, encodings


def _decoder(encoded_data: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    df = encoded_data.copy()

    for col, encoding_info in encoders.items():
        col_type = encoding_info["type"]

        if col_type == "ordinal":
            # Reverse the custom ordinal encoding
            mapping = encoding_info["mapping"]
            reverse_mapping = {v: k for k, v in mapping.items()}

            # Ensure the encoded values are integers within the valid range
            max_code = max(mapping.values())
            min_code = min(mapping.values())
            df[col] = df[col].clip(lower=min_code, upper=max_code).round().astype(int)

            df[col] = df[col].map(reverse_mapping)

        elif col_type == "label":
            # Reverse label encoding
            le = encoding_info["encoder"]
            df[col] = le.inverse_transform(df[col].astype(int))

        else:
            raise ValueError(f"Unknown encoding type '{col_type}' for column '{col}'.")

    return df


def _compute_higher_moments(series: pd.Series) -> dict:
    """
    Function to compute the first four moments of a Series.
    """
    moments = {
        "Mean": np.mean(series),
        "Variance": np.var(series),
        "Skewness": stats.skew(series),
        "Kurtosis": stats.kurtosis(
            series, fisher=True
        ),  # Fisher's definition (subtract 3)
    }
    return moments


def _compute_moments_for_all_columns(data: pd.DataFrame) -> pd.DataFrame:
    """
    Function to compute higher moments for all columns in a DataFrame.
    """
    moments_dict = {}
    for col in data.columns:
        moments_dict[col] = _compute_higher_moments(data[col])

    # Convert the dictionary to a DataFrame
    return pd.DataFrame(moments_dict)


def _compute_tail_movements(
    encoded_data: pd.DataFrame, quantile: float = 0.95
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute upper and lower tail dependence coefficients between the columns of a dataframe.

    This function calculates the proportion of data points where both variables in a pair
    exceed (upper tail) or fall below (lower tail) their respective quantile thresholds,
    resulting in two matrices analogous to correlation matrices.

    Inputs
    ------
    encoded_data: pd.DataFrame
        Pandas DataFrame containing the encoded data. Categorical data should be numerically encoded.

    quantile: float (default=0.9)
        The quantile threshold defining the upper tail. The lower tail is defined by (1 - quantile).

    Returns
    -------
    upper_tmm: pd.DataFrame
        An n by n DataFrame of upper tail dependence coefficients, where n is the number of columns.

    lower_tmm: pd.DataFrame
        An n by n DataFrame of lower tail dependence coefficients, where n is the number of columns.
    """
    cols = encoded_data.columns
    n = len(cols)

    # Initialise DataFrames for upper and lower tail movement
    upper_tmm = pd.DataFrame(np.zeros((n, n)), index=cols, columns=cols)
    lower_tmm = pd.DataFrame(np.zeros((n, n)), index=cols, columns=cols)

    # Compute upper and lower quantile thresholds for each column
    upper_thresholds = {col: encoded_data[col].quantile(quantile) for col in cols}
    lower_thresholds = {col: encoded_data[col].quantile(1 - quantile) for col in cols}

    # Compute upper and lower tail dependence for all pairs of columns
    for col1, col2 in product(cols, repeat=2):
        if col1 == col2:
            # Perfect dependence of a variable with itself
            upper_tmm.loc[col1, col2] = 1.0
            lower_tmm.loc[col1, col2] = 1.0
        else:
            # Upper tail
            u_cond = (encoded_data[col1] > upper_thresholds[col1]) & (
                encoded_data[col2] > upper_thresholds[col2]
            )
            utm = np.mean(u_cond)

            # Lower tail
            l_cond = (encoded_data[col1] < lower_thresholds[col1]) & (
                encoded_data[col2] < lower_thresholds[col2]
            )
            ltm = np.mean(l_cond)

            upper_tmm.loc[col1, col2] = utm
            upper_tmm.loc[col2, col1] = utm  # Ensure symmetry
            lower_tmm.loc[col1, col2] = ltm
            lower_tmm.loc[col2, col1] = ltm  # Ensure symmetry

    return upper_tmm, lower_tmm


def _energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute the multivariate energy distance between two samples X and Y.

    Parameters
    ----------
    X : np.ndarray
        Sample from the first distribution, shape (n, d), where n is the number of observations
        and d is the dimensionality.
    Y : np.ndarray
        Sample from the second distribution, shape (m, d).

    Returns
    -------
    float
        The energy distance between the distributions of X and Y.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    n, _ = X.shape
    m, _ = Y.shape

    # Compute pairwise distances
    dist_x = cdist(X, X, metric="euclidean")
    dist_y = cdist(Y, Y, metric="euclidean")
    dist_xy = cdist(X, Y, metric="euclidean")

    # For within-sample distances, exclude diagonal elements (distance to self = 0)
    # We average only over distinct pairs i < j.
    # Number of such pairs in X is n*(n-1)/2 and in Y is m*(m-1)/2.
    # For cross-sample pairs, there are n*m pairs.
    sum_x = dist_x[np.triu_indices(n, k=1)].sum()
    sum_y = dist_y[np.triu_indices(m, k=1)].sum()
    sum_xy = dist_xy.sum()

    # Compute expectations
    E_xx = sum_x / (n * (n - 1) / 2) if n > 1 else 0.0
    E_yy = sum_y / (m * (m - 1) / 2) if m > 1 else 0.0
    E_xy = sum_xy / (n * m)

    # Energy distance squared
    # D^2(X,Y) = 2*E||X-Y|| - E||X-X'|| - E||Y-Y'||
    D2 = 2 * E_xy - E_xx - E_yy

    # Return energy distance (the square root of D^2)
    return np.sqrt(D2) if D2 > 0 else 0.0


def _approximate_energy_distance(
    X, Y, sample_size=1000, random_state: int | None = None
):
    """
    Compute the multivariate energy distance between two samples X and Y.

    Parameters
    ----------
    X : np.ndarray
        Sample from the first distribution, shape (n, d), where n is the number of observations
        and d is the dimensionality.
    Y : np.ndarray
        Sample from the second distribution, shape (m, d).

    Returns
    -------
    float
        The energy distance between the distributions of X and Y.
    """
    rng = np.random.default_rng(0 if random_state is None else random_state)
    if len(X) > sample_size:
        X = X[rng.choice(len(X), sample_size, replace=False)]
    if len(Y) > sample_size:
        Y = Y[rng.choice(len(Y), sample_size, replace=False)]
    return _energy_distance(X, Y)
