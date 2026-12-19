"""Reproducible mathematical demonstration on synthetic data only.

This demo validates numerical routines. It does NOT train or validate a
medical classifier and must not be interpreted as patient-level evidence.
Run: python demo.py
"""
import numpy as np
from src.svd import truncated_svd
from src.rpca import robust_pca
from src.tensor import hosvd

def main():
    rng = np.random.default_rng(7)
    # Low-rank matrix plus sparse corruption
    u = rng.normal(size=(64, 3))
    v = rng.normal(size=(3, 48))
    low_rank = u @ v
    sparse = np.zeros((64, 48))
    idx = rng.choice(sparse.size, size=120, replace=False)
    sparse.flat[idx] = rng.normal(0, 5, size=len(idx))
    observed = low_rank + sparse + 0.03*rng.normal(size=low_rank.shape)

    approx, _, singular, _ = truncated_svd(observed, rank=3)
    l, s, info = robust_pca(observed, tol=1e-6, max_iter=1500)

    tensor = rng.normal(size=(24, 20, 8, 3))
    core, factors, recon = hosvd(tensor, ranks=(8, 8, 4, 2))

    print("SVD rank-3 relative error:", round(np.linalg.norm(observed-approx)/np.linalg.norm(observed), 4))
    print("RPCA iterations:", info["iterations"])
    print("RPCA relative constraint error:", round(info["relative_error"], 8))
    print("RPCA reconstruction error:", round(np.linalg.norm(observed-l-s)/np.linalg.norm(observed), 8))
    print("Tucker/HOSVD relative reconstruction error:", round(np.linalg.norm(tensor-recon)/np.linalg.norm(tensor), 4))
    print("\nIMPORTANT: synthetic numerical demonstration only; no medical conclusions.")

if __name__ == "__main__":
    main()
