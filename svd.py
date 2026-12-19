"""Low-rank approximation by truncated singular value decomposition."""
import numpy as np

def truncated_svd(matrix: np.ndarray, rank: int):
    """Return rank-k reconstruction and SVD factors.

    Parameters
    ----------
    matrix : 2-D array
    rank : retained rank, between 1 and min(matrix.shape)
    """
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if not 1 <= rank <= min(a.shape):
        raise ValueError("rank must be between 1 and min(matrix.shape)")
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    approx = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
    return approx, u[:, :rank], s[:rank], vt[:rank, :]

def energy_ratio(singular_values: np.ndarray, rank: int) -> float:
    """Fraction of squared singular-value energy retained by rank-k."""
    s = np.asarray(singular_values, dtype=float)
    total = np.sum(s ** 2)
    if total == 0:
        return 0.0
    return float(np.sum(s[:rank] ** 2) / total)
