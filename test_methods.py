import numpy as np
from src.svd import truncated_svd
from src.rpca import robust_pca
from src.tensor import hosvd

def test_svd_shapes_and_rank():
    a = np.arange(30, dtype=float).reshape(6, 5)
    rec, u, s, vt = truncated_svd(a, 2)
    assert rec.shape == a.shape
    assert u.shape == (6, 2)
    assert s.shape == (2,)
    assert vt.shape == (2, 5)

def test_rpca_reconstruction():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 2)) @ rng.normal(size=(2, 15))
    l, s, info = robust_pca(a, max_iter=1500, tol=1e-6)
    assert np.linalg.norm(a-l-s) / np.linalg.norm(a) < 1e-4

def test_hosvd_shapes():
    x = np.random.default_rng(0).normal(size=(8, 7, 5))
    core, factors, rec = hosvd(x, (4, 4, 3))
    assert rec.shape == x.shape
    assert core.shape == (4, 4, 3)
    assert len(factors) == 3
