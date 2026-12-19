"""Robust PCA using the inexact augmented Lagrange multiplier method.

Solves approximately:
    min ||L||_* + lambda ||S||_1
    subject to M = L + S.

This separates low-rank structure from sparse deviations; it does NOT
identify the sparse component as cancer or the low-rank component as inflammation.
"""
import numpy as np

def _soft_threshold(x, tau):
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)

def _svd_threshold(x, tau):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    s_new = np.maximum(s - tau, 0.0)
    return (u * s_new) @ vt

def robust_pca(matrix, lam=None, tol=1e-7, max_iter=1000):
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if not np.all(np.isfinite(m)):
        raise ValueError("matrix contains NaN or infinite values")
    norm_f = np.linalg.norm(m, "fro")
    if norm_f == 0:
        return np.zeros_like(m), np.zeros_like(m), {"iterations": 0, "relative_error": 0.0}
    if lam is None:
        lam = 1.0 / np.sqrt(max(m.shape))
    # Inexact ALM initialization
    norm_two = np.linalg.norm(m, 2)
    norm_inf = np.max(np.abs(m)) / lam
    dual_norm = max(norm_two, norm_inf)
    y = m / dual_norm
    mu = 1.25 / norm_two if norm_two > 0 else 1.0
    mu_bar = mu * 1e7
    rho = 1.5
    l = np.zeros_like(m)
    s = np.zeros_like(m)
    d_norm = norm_f

    rel = np.inf
    for it in range(1, max_iter + 1):
        l = _svd_threshold(m - s + y / mu, 1.0 / mu)
        s = _soft_threshold(m - l + y / mu, lam / mu)
        z = m - l - s
        y = y + mu * z
        rel = np.linalg.norm(z, "fro") / d_norm
        if rel < tol:
            break
        mu = min(mu * rho, mu_bar)
    return l, s, {"iterations": it, "relative_error": float(rel)}
