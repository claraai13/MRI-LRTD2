"""Feature extraction for a co-registered 4-D MRI array (H,W,Z,M)."""
import numpy as np
from .tensor import hosvd
from .rpca import robust_pca

def extract_features(volume, svd_rank=8, tensor_ranks=(8, 8, 4, 4)):
    """Extract exploratory global features from a 4-D array.

    The input is expected to be pre-registered and intensity-normalized.
    This baseline is a research prototype, not a validated clinical pipeline.
    """
    x = np.asarray(volume, dtype=float)
    if x.ndim != 4:
        raise ValueError("volume must have shape (height, width, slices, modalities)")
    if not np.all(np.isfinite(x)):
        raise ValueError("volume contains NaN or infinite values")
    # Flatten spatial positions and stack modalities/slices as observations.
    matrix = x.reshape(-1, x.shape[-1])
    l, s, rpca_info = robust_pca(matrix, max_iter=500)
    singular = np.linalg.svd(l, compute_uv=False)
    k = min(svd_rank, len(singular))
    svd_part = singular[:k]
    if k < svd_rank:
        svd_part = np.pad(svd_part, (0, svd_rank-k))
    # Clip requested tensor ranks to valid mode dimensions.
    ranks = tuple(min(int(r), int(dim)) for r, dim in zip(tensor_ranks, x.shape))
    core, factors, recon = hosvd(x, ranks)
    core_values = np.array([np.mean(core), np.std(core), np.linalg.norm(core)])
    sparse_values = np.array([
        np.mean(np.abs(s)),
        np.std(s),
        np.mean(np.abs(s) > 1e-8)
    ])
    residual = float(np.linalg.norm(x - recon) / (np.linalg.norm(x) + 1e-12))
    return np.concatenate([
        np.array([np.mean(x), np.std(x), np.percentile(x, 10), np.percentile(x, 50),
                  np.percentile(x, 90)]),
        svd_part, core_values, sparse_values, np.array([residual])
    ])
