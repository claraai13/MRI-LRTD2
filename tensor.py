"""Higher-order SVD (HOSVD) / Tucker approximation."""
import numpy as np

def unfold(tensor, mode):
    """Mode-n unfolding with the selected mode moved to the first axis."""
    x = np.asarray(tensor, dtype=float)
    if not 0 <= mode < x.ndim:
        raise ValueError("invalid mode")
    return np.reshape(np.moveaxis(x, mode, 0), (x.shape[mode], -1))

def mode_product(tensor, matrix, mode):
    """Multiply tensor along one mode by a 2-D matrix."""
    x = np.asarray(tensor, dtype=float)
    m = np.asarray(matrix, dtype=float)
    moved = np.moveaxis(x, mode, 0)
    result = np.tensordot(m, moved, axes=(1, 0))
    return np.moveaxis(result, 0, mode)

def hosvd(tensor, ranks):
    """Compute truncated HOSVD.

    ranks has one retained rank for each tensor mode.
    Returns (core, factor_matrices, reconstruction).
    """
    x = np.asarray(tensor, dtype=float)
    if len(ranks) != x.ndim:
        raise ValueError("one rank is required for every tensor mode")
    factors = []
    for mode, rank in enumerate(ranks):
        mat = unfold(x, mode)
        u, _, _ = np.linalg.svd(mat, full_matrices=False)
        if not 1 <= rank <= min(mat.shape):
            raise ValueError(f"invalid rank for mode {mode}")
        factors.append(u[:, :rank])
    core = x
    for mode, factor in enumerate(factors):
        core = mode_product(core, factor.T, mode)
    recon = core
    for mode, factor in enumerate(factors):
        recon = mode_product(recon, factor, mode)
    return core, factors, recon
