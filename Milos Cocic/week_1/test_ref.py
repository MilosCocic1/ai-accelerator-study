"""
Testovi za ref.py. Pokretanje: pytest -q test_ref.py

Struktura (vodič, "layered tests"):
  1. referenca naspram nezavisnog orakla (NumPy u float64)
  2. shape matrica: 1x1, neparni, nekvadratni, batch, druge ose
  3. dtype: FP32 i FP16, tolerancija iz error budget-a, ne "na oko"
  4. ivični slučajevi: veliki brojevi, nule, jednake vrednosti
  5. invarijante: suma = 1, pomeraj, raspored memorije ne menja rezultat
"""
import numpy as np
import pytest

from ref import (matmul_bt_ref, matmul_flops, matmul_ref, softmax,
                 softmax_ref, sum_ref)

RNG = np.random.default_rng(1234)          # fiksan seed = ponovljiv test


def eps(dtype):
    """Mašinski epsilon: razmak od 1.0 do sledećeg broja u datom formatu."""
    return float(np.finfo(dtype).eps)


# ============================================================ sum_ref

SUM_SHAPES = [(1,), (7,), (3, 5), (2, 5, 8), (4, 1, 3)]


@pytest.mark.parametrize("shape", SUM_SHAPES)
def test_sum_ref_matches_numpy_all_axes(shape):
    x = RNG.standard_normal(shape).astype(np.float32)
    for ax in range(len(shape)):
        expected = x.astype(np.float64).sum(axis=ax)     # orakl u višoj preciznosti
        got = sum_ref(x, axis=ax)
        assert got.shape == expected.shape
        # Error budget za sekvencijalnu sumu n brojeva: |greška| <= n * eps * sum|x|
        n = shape[ax]
        bound = n * eps(np.float32) * np.abs(x.astype(np.float64)).sum(axis=ax)
        assert np.all(np.abs(got - expected) <= bound + 1e-12)


def test_sum_fp16_accumulator_stalls_at_2048():
    # Oblast 3: FP16 ima 11 značajnih bitova -> celi brojevi tačni samo do 2^11
    x = np.ones(10_000, dtype=np.float16)
    assert sum_ref(x, acc_dtype=np.float16) == 2048
    assert sum_ref(x, acc_dtype=np.float32) == 10_000   # FP32 akumulator je u redu


# ============================================================ matmul_ref

MATMUL_SHAPES = [
    (1, 1, 1),     # najmanji slučaj
    (1, 7, 1),     # vektor-red puta vektor-kolona
    (5, 7, 3),     # nekvadratno, neparno
    (4, 4, 4),     # kvadratno
    (3, 16, 9),    # K = 16 (kao u pitanju 5)
    (8, 1, 6),     # K = 1, spoljašnji proizvod
]


def matmul_bound(A, B, dtype):
    """Error budget za dot product dužine K (standardna analiza zaokruživanja):
    |C_izračunato - C_tačno| <= K * eps * (|A| @ |B|)  (po elementu)."""
    K = A.shape[1]
    return K * eps(dtype) * (np.abs(A).astype(np.float64) @ np.abs(B).astype(np.float64))


@pytest.mark.parametrize("M,K,N", MATMUL_SHAPES)
def test_matmul_ref_fp32(M, K, N):
    A = RNG.standard_normal((M, K)).astype(np.float32)
    B = RNG.standard_normal((K, N)).astype(np.float32)
    expected = A.astype(np.float64) @ B.astype(np.float64)
    got = matmul_ref(A, B)
    assert got.shape == (M, N)
    assert np.all(np.abs(got - expected) <= matmul_bound(A, B, np.float32))


@pytest.mark.parametrize("M,K,N", MATMUL_SHAPES)
def test_matmul_ref_fp16_inputs_fp32_accumulate(M, K, N):
    # "FP16 ulazi, FP32 akumulacija": ulazi su tačno FP16 brojevi,
    # a greška dolazi samo od FP32 akumulacije, ne od FP16.
    A = RNG.standard_normal((M, K)).astype(np.float16)
    B = RNG.standard_normal((K, N)).astype(np.float16)
    expected = A.astype(np.float64) @ B.astype(np.float64)
    got = matmul_ref(A, B, acc_dtype=np.float32)
    assert np.all(np.abs(got - expected) <= matmul_bound(A, B, np.float32))


def test_matmul_fp16_accumulator_is_worse_than_fp32():
    # Duga suma (K = 4096) otkriva razliku između akumulatora
    K = 4096
    A = np.ones((1, K), dtype=np.float16)
    B = np.ones((K, 1), dtype=np.float16)
    assert matmul_ref(A, B, acc_dtype=np.float32)[0, 0] == K
    assert matmul_ref(A, B, acc_dtype=np.float16)[0, 0] == 2048     # zaglavio


@pytest.mark.parametrize("M,K,N", MATMUL_SHAPES)
def test_matmul_transposed_layout_gives_identical_result(M, K, N):
    # Pitanje 5: drugačiji raspored u memoriji, ista matematika, isti redosled sabiranja
    A = RNG.standard_normal((M, K)).astype(np.float32)
    B = RNG.standard_normal((K, N)).astype(np.float32)
    np.testing.assert_array_equal(matmul_bt_ref(A, B), matmul_ref(A, B))


def test_matmul_noncontiguous_input():
    # View sa "rupama" (kao a[:, ::2]) mora da radi isto kao kopija
    big = RNG.standard_normal((5, 14)).astype(np.float32)
    A = big[:, ::2]                                   # (5, 7), nije contiguous
    assert not A.flags["C_CONTIGUOUS"]
    B = RNG.standard_normal((7, 3)).astype(np.float32)
    np.testing.assert_array_equal(matmul_ref(A, B), matmul_ref(A.copy(), B))


def test_matmul_shape_mismatch_raises():
    with pytest.raises(ValueError):
        matmul_ref(np.ones((2, 3)), np.ones((4, 2)))


def test_batched_matmul_equals_loop_of_refs():
    # Batched matmul = nezavisan 2-D matmul za svaki element batch-a
    A = RNG.standard_normal((4, 5, 6)).astype(np.float32)
    W = RNG.standard_normal((6, 3)).astype(np.float32)   # iste težine za ceo batch
    got = A @ W                                           # W se broadcastuje
    assert got.shape == (4, 5, 3)
    for b in range(A.shape[0]):
        assert np.all(np.abs(got[b] - matmul_ref(A[b], W)) <= 2 * matmul_bound(A[b], W, np.float32))


def test_matmul_flops():
    assert matmul_flops(M=5, N=3, K=7) == 210


# ============================================================ softmax

SOFTMAX_CASES = [
    ((1,), -1),
    ((7,), -1),
    ((3, 7), -1),      # nekvadratno: hvata grešku sa keepdims
    ((3, 7), 0),
    ((5, 5), -1),      # kvadratno
    ((2, 5, 8), -1),   # (batch, seq, hidden)
    ((2, 5, 8), 1),
]


@pytest.mark.parametrize("shape,axis", SOFTMAX_CASES)
def test_softmax_matches_ref(shape, axis):
    x = RNG.standard_normal(shape) * 3
    np.testing.assert_allclose(softmax(x, axis=axis), softmax_ref(x, axis=axis),
                               rtol=1e-12, atol=1e-15)   # float64: obe verzije ~1e-16


@pytest.mark.parametrize("shape,axis", SOFTMAX_CASES)
def test_softmax_sums_to_one(shape, axis):
    x = RNG.standard_normal(shape)
    np.testing.assert_allclose(softmax(x, axis=axis).sum(axis=axis), 1.0, rtol=1e-12)


def test_softmax_large_values_no_nan():
    x = np.array([1000.0, 1001.0, 1002.0])
    y = softmax(x)
    assert np.all(np.isfinite(y))
    np.testing.assert_allclose(y, softmax_ref(x), rtol=1e-12)


def test_softmax_very_negative_values():
    x = np.array([-1000.0, -1001.0, -1002.0])
    assert np.all(np.isfinite(softmax(x)))


def test_softmax_shift_invariance():
    x = RNG.standard_normal((3, 7))
    np.testing.assert_allclose(softmax(x), softmax(x + 100.0), rtol=1e-12)


def test_softmax_equal_values_uniform():
    x = np.zeros((2, 4))
    np.testing.assert_allclose(softmax(x), 0.25)


def test_softmax_square_matrix_without_keepdims_would_be_wrong():
    # Dokumentuje zamku: kod kvadratne matrice greška bez keepdims prolazi tiho
    y = RNG.standard_normal((5, 5))
    wrong = y - y.max(axis=-1)               # radi bez greške, ali pogrešno
    right = y - y.max(axis=-1, keepdims=True)
    assert wrong.shape == right.shape
    assert not np.allclose(wrong, right)


def test_softmax_fp16_close_to_ref():
    # FP16 izlaz: razmak oko vrednosti <= 1 je eps16 ~ 1e-3
    x = RNG.standard_normal((4, 9)).astype(np.float16)
    got = softmax(x).astype(np.float64)
    expected = softmax_ref(x)                # referenca radi u float64
    np.testing.assert_allclose(got, expected, atol=4 * eps(np.float16), rtol=0)
