"""Fixed-geometry Student-t mixtures used in the controlled experiments."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FixedStudentTMixtureGeometry:
    """Reusable geometry for a pure multivariate Student-t mixture."""

    weights: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    base_correlation: np.ndarray
    alpha: float
    mean_scale: float
    geometry_seed: int | None = None

    @property
    def K(self) -> int:
        return int(len(self.weights))

    @property
    def dim(self) -> int:
        return int(self.means.shape[1])

    @property
    def K_eff(self) -> float:
        return float(1.0 / np.sum(np.square(self.weights)))

    def project(self, dim: int) -> "FixedStudentTMixtureGeometry":
        dim = int(dim)
        if dim < 1 or dim > self.dim:
            raise ValueError(f"dim must be in [1, {self.dim}], got {dim}.")
        return FixedStudentTMixtureGeometry(
            weights=self.weights.copy(),
            means=self.means[:, :dim].copy(),
            scales=self.scales[:, :dim].copy(),
            base_correlation=self.base_correlation[:dim, :dim].copy(),
            alpha=self.alpha,
            mean_scale=self.mean_scale,
            geometry_seed=self.geometry_seed,
        )


def _covariance_to_correlation(cov: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, dtype=float)
    diag = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(diag, diag)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    return corr


def construct_fixed_student_t_geometry(
    *,
    dim: int,
    K: int,
    alpha: float = 0.1,
    mean_scale: float = 4.0,
    random_state: int | None = None,
) -> FixedStudentTMixtureGeometry:
    """Construct reusable weights, means, scales, and correlation geometry."""
    dim = int(dim)
    K = int(K)
    if dim < 1:
        raise ValueError("dim must be positive.")
    if K < 1:
        raise ValueError("K must be positive.")
    alpha = float(alpha)
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    mean_scale = float(mean_scale)
    if mean_scale <= 0:
        raise ValueError("mean_scale must be positive.")

    rng = np.random.default_rng(random_state)
    weights = rng.dirichlet(np.full(K, alpha))
    means = rng.uniform(-mean_scale, mean_scale, size=(K, dim))
    scales = rng.uniform(0.75, 1.5, size=(K, dim))
    cov = np.asarray(generate_random_covariance(dim, rng=rng), dtype=float)
    base_correlation = _covariance_to_correlation(cov)
    return FixedStudentTMixtureGeometry(
        weights=weights,
        means=means,
        scales=scales,
        base_correlation=base_correlation,
        alpha=alpha,
        mean_scale=mean_scale,
        geometry_seed=random_state,
    )


def fixed_student_t_scale_matrices(
    geometry: FixedStudentTMixtureGeometry, *, rho: float
) -> np.ndarray:
    """Return component scale matrices for a dependence-strength value."""
    rho = float(rho)
    if rho < 0.0 or rho > 1.0:
        raise ValueError("rho must be between 0 and 1.")
    dim = geometry.dim
    corr = (1.0 - rho) * np.eye(dim) + rho * geometry.base_correlation
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    scales = np.asarray(geometry.scales, dtype=float)
    return scales[:, :, None] * corr[None, :, :] * scales[:, None, :]


def _bin_categorical_axes(
    samples_df: pd.DataFrame,
    categorical_axes: list | None,
    *,
    bins: int,
    binning: str,
) -> pd.DataFrame:
    if not categorical_axes:
        return samples_df
    for axis in categorical_axes:
        if axis not in samples_df.columns:
            continue
        if binning == "quantile":
            try:
                samples_df[axis] = pd.qcut(
                    samples_df[axis],
                    q=bins,
                    labels=False,
                    duplicates="drop",
                )
            except ValueError:
                samples_df[axis] = 0
        else:
            samples_df[axis] = pd.cut(
                samples_df[axis],
                bins=bins,
                labels=False,
                include_lowest=True,
            )
    return samples_df


def construct_fixed_student_t_mix(
    n: int,
    dim: int,
    nu: float,
    K: int,
    *,
    alpha: float = 0.1,
    rho: float = 0.75,
    mean_scale: float = 4.0,
    geometry_seed: int | None = None,
    sample_seed: int | None = None,
    geometry_dim: int | None = None,
    categorical_axes: list | None = None,
    bins: int = 5,
    binning: str = "quantile",
    return_labels: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Generate data from a fixed-geometry pure Student-t mixture."""
    n = int(n)
    dim = int(dim)
    geometry_dim = int(geometry_dim if geometry_dim is not None else dim)
    if n < 1:
        raise ValueError("n must be positive.")
    if dim < 1:
        raise ValueError("dim must be positive.")
    if geometry_dim < dim:
        raise ValueError("geometry_dim must be at least dim.")
    if float(nu) <= 0:
        raise ValueError("nu must be positive.")

    geometry = construct_fixed_student_t_geometry(
        dim=geometry_dim,
        K=K,
        alpha=alpha,
        mean_scale=mean_scale,
        random_state=geometry_seed,
    )
    rng = np.random.default_rng(sample_seed)
    scale_matrices = fixed_student_t_scale_matrices(geometry, rho=rho)
    component_sizes = rng.multinomial(n, geometry.weights)
    samples = []
    labels = []
    for component, n_component in enumerate(component_sizes):
        if n_component <= 0:
            continue
        sample = _simulate_multivariate_t(
            geometry.means[component],
            scale_matrices[component],
            float(nu),
            int(n_component),
            rng=rng,
        )
        samples.append(sample)
        labels.append(np.full(int(n_component), component, dtype=int))

    sample_array = np.vstack(samples)
    label_array = np.concatenate(labels)
    idx = rng.permutation(sample_array.shape[0])
    sample_array = sample_array[idx]
    label_array = label_array[idx]
    sample_array = sample_array[:, :dim]
    columns = [f"Dim{i}" for i in range(dim)]
    samples_df = pd.DataFrame(sample_array, columns=columns)
    if categorical_axes:
        cat_axes = [f"Dim{int(axis)}" for axis in categorical_axes]
        samples_df = _bin_categorical_axes(
            samples_df, cat_axes, bins=bins, binning=binning
        )
    if return_labels:
        return samples_df, label_array
    return samples_df


def generate_random_covariance(
    dim: int,
    epsilon: float = 1e-6,
    cond_threshold: float = 1e6,
    lambda0: float = 1e-6,
    growth: float = 10.0,
    max_iter: int = 6,
    rng: np.random.Generator | None = None,
) -> list:
    rng = np.random.default_rng() if rng is None else rng
    """
    Generate a random SPD covariance matrix with controlled condition number.
    Start from A A^T + epsilon I, then if cond > threshold, add lambda*I with
    geometrically increasing lambda until well-conditioned. Final fallback:
    eigenvalue floor.
    """
    A = rng.standard_normal((dim, dim))
    cov = (A @ A.T) + epsilon * np.eye(dim)

    lam = lambda0
    for _ in range(max_iter):
        try:
            c = np.linalg.cond(cov)
        except Exception:
            c = np.inf
        if np.isfinite(c) and c <= cond_threshold:
            return cov.tolist()
        cov = cov + lam * np.eye(dim)
        lam *= growth

    # Fallback: lift tiny eigenvalues to a small floor
    w, V = np.linalg.eigh(cov)
    w = np.maximum(w, 1e-4)
    cov = (V * w) @ V.T
    return cov.tolist()


def _simulate_multivariate_t(mean, cov, df, size, rng):
    dim = len(mean)
    g = rng.gamma(df / 2.0, 2.0 / df, size=size)
    z = rng.multivariate_normal(np.zeros(dim), cov, size)
    return mean + z / np.sqrt(g)[:, None]
