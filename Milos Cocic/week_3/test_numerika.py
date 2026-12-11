"""Testovi samog orakla (granice greške): mora biti ZDRAV (ne obara ispravan kod) i OSETLJIV (obara bug).
Čist NumPy, bez Triton-a i GPU-a."""
import numpy as np
import pytest
from numerika import dot_sequential, dot_blocked, dot_splitk, matmul_bound, rel_err, U32, U16

rng = np.random.default_rng(7)


def _check(a, b, c, out_u):
    ref = (a.astype(np.float64) * b).sum(1)
    s = (np.abs(a.astype(np.float64)) * np.abs(b)).sum(1)
    return (np.abs(c.astype(np.float64) - ref) <= matmul_bound(s, np.abs(ref), a.shape[1], out_u)).all()


@pytest.mark.parametrize("K", [1, 7, 64, 1000])
@pytest.mark.parametrize("dist", ["randn", "uniform", "veliki+mali"])
@pytest.mark.parametrize("order", ["seq", "blocked", "splitk", "pairwise"])
def test_bound_is_sound_for_any_order(K, dist, order):
    shape = (300, K)
    if dist == "randn":
        a, b = rng.standard_normal(shape), rng.standard_normal(shape)
    elif dist == "uniform":
        a, b = rng.random(shape), rng.random(shape)
    else:                                   # kancelacija: veliki i mali brojevi pomešani
        a = rng.standard_normal(shape) * np.where(rng.random(shape) < 0.1, 1e4, 1e-2)
        b = rng.standard_normal(shape)
    a, b = a.astype(np.float32), b.astype(np.float32)
    f = {"seq": dot_sequential, "blocked": lambda a, b: dot_blocked(a, b, 32),
         "splitk": lambda a, b: dot_splitk(a, b, 3), "pairwise": lambda a, b: (a * b).sum(1, dtype=np.float32)}[order]
    assert _check(a, b, f(a, b), U32)


@pytest.mark.parametrize("K", [64, 1024])
def test_bound_rejects_fp16_accumulator(K):
    a = rng.standard_normal((500, K)).astype(np.float16)
    b = rng.standard_normal((500, K)).astype(np.float16)
    assert _check(a, b, dot_sequential(a, b).astype(np.float16), U16)          # ispravno: FP32 acc
    assert not _check(a, b, dot_sequential(a, b, np.float16), U16)             # bug: FP16 acc


def test_bound_rejects_silent_bf16_inputs():
    a = rng.random((500, 512)).astype(np.float32); b = rng.random((500, 512)).astype(np.float32)
    bf = lambda x: (x.view(np.uint32) & 0xFFFF0000).view(np.float32)
    assert not _check(a, b, dot_sequential(bf(a), bf(b)), U32)


def test_zero_mean_error_does_not_grow_with_K():
    """Higham–Mary (2020): za podatke srednje vrednosti 0 greška je reda u, nezavisno od K."""
    med = [np.median(rel_err(dot_sequential(a, b), a, b)) / U32 for K in (64, 4096)
           for a, b in [(rng.standard_normal((500, K)).astype(np.float32),
                         rng.standard_normal((500, K)).astype(np.float32))]]
    assert med[1] < 2 * med[0] and med[1] < 1.0


def test_positive_data_error_grows_like_sqrt_K():
    med = [np.median(rel_err(dot_sequential(a, b), a, b)) / U32 for K in (256, 4096)
           for a, b in [(rng.random((500, K)).astype(np.float32), rng.random((500, K)).astype(np.float32))]]
    assert 2.5 < med[1] / med[0] < 6.5          # √16 = 4


def test_deterministic_bound_misses_bf16_at_large_K_but_median_check_catches_it():
    """Pitanje 5: worst-case granica raste ∝ K, a greška BF16 ulaza (srednja 0) opada ∝ 1/√K,
    pa na K = 8192 bug PROLAZI zdrav oracle. Median provera (ispravno ~0,23 u, prag 10 u) ga hvata."""
    from numerika import median_error_u
    K = 8192
    a = rng.standard_normal((200, K)).astype(np.float32)
    b = rng.standard_normal((200, K)).astype(np.float32)
    bf = lambda x: (x.view(np.uint32) & 0xFFFF0000).view(np.float32)
    ref = (a.astype(np.float64) * b).sum(1); s = (np.abs(a.astype(np.float64)) * np.abs(b)).sum(1)
    good, bug = dot_sequential(a, b), dot_sequential(bf(a), bf(b))
    assert _check(a, b, good, U32) and _check(a, b, bug, U32)          # zdrav oracle ne vidi bug
    assert median_error_u(good, ref, s) < 10 < median_error_u(bug, ref, s)
