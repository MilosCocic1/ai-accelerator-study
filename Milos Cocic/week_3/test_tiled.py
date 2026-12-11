"""Testovi za tiled_triton.matmul: ivični oblici, rasporedi u memoriji, specijalne vrednosti.

Očekivani izlaz NE dolazi iz implementacije koja se testira: referenca je FP64 matmul istih ulaza.
Bez GPU-a: Triton interpreter (CPU) sa malim tile-om 16x16x16, da ivični slučajevi ostanu mali.
Na GPU-u: pravi kernel sa tile-ovima koje koristimo u nedelji (64x64x32, 128x64x32).
"""
import os
import torch

ON_GPU = torch.cuda.is_available()
if not ON_GPU:
    os.environ["TRITON_INTERPRET"] = "1"        # mora pre importa triton-a

import pytest
from tiled_triton import matmul
from numerika import matmul_bound, median_error_u

DEV = "cuda" if ON_GPU else "cpu"
TILES = [(64, 64, 32), (128, 64, 32)] if ON_GPU else [(16, 16, 16)]
U = {torch.float32: 2.0 ** -24, torch.float16: 2.0 ** -11}   # jedinična greška zaokruživanja


def edge_sizes(T):
    """Za tile T: 1, T-1, T, T+1, 2T+1 i jedan prost broj. Svaka vrednost ima razlog:
    1 = degenerisan (GEMV), T-1 = jedan tile sa maskom, T = tačno bez maske, T+1 = skoro prazan drugi tile,
    2T+1 = pun + rep, prost = nikad umnožak ničega."""
    return sorted({1, T - 1, T, T + 1, 2 * T + 1, 37})


def bound(a, b, out_dtype):
    """Error budget iz Oblasti 5 (numerika.matmul_bound): γ_K·(|A|@|B|) za FP32 akumulaciju
    + u_out·(|C_ref| + ...) za jedno zaokruživanje izlaza. Zdrava za svaki redosled sabiranja."""
    K = a.shape[1]
    scale = a.double().abs() @ b.double().abs()
    ref_abs = (a.double() @ b.double()).abs()
    return matmul_bound(scale, ref_abs, K, U[out_dtype])


def check(a, b, **kw):
    c = matmul(a, b, **kw)
    ref = a.double() @ b.double()
    assert c.shape == ref.shape and c.dtype == a.dtype
    err = (c.double() - ref).abs()
    lim = bound(a, b, c.dtype)
    bad = err > lim
    assert not bad.any(), f"{int(bad.sum())} elemenata van granice, max err/lim = {(err / lim.clamp_min(1e-300)).max():.2f}"
    return c


def rnd(*shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).to(dtype).to(DEV)


# ---------------------------------------------------------------- oblici
def _shapes():
    out = []
    for BM, BN, BK in TILES:
        for M in edge_sizes(BM):
            out.append(((M, BN + 1, BK + 1), (BM, BN, BK)))
        for N in edge_sizes(BN):
            out.append(((BM + 1, N, 2 * BK + 1), (BM, BN, BK)))
        for K in edge_sizes(BK):
            out.append(((BM - 1, BN + 1, K), (BM, BN, BK)))
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape,tile", _shapes(), ids=lambda x: "x".join(map(str, x)))
def test_edge_shapes(shape, tile, dtype):
    M, N, K = shape
    BM, BN, BK = tile
    check(rnd(M, K, dtype=dtype, seed=1), rnd(K, N, dtype=dtype, seed=2), BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)


@pytest.mark.parametrize("group_m", [1, 3, 8])
def test_grouped_ordering_covers_every_tile_once(group_m):
    # broj tile-ova po M (5) nije umnožak GROUP_M: poslednja grupa je kraća
    BM, BN, BK = TILES[0]
    a, b = rnd(5 * BM - 3, 2 * BK), rnd(2 * BK, 3 * BN + 1)
    check(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=group_m)


# ---------------------------------------------------------------- raspored u memoriji
@pytest.mark.parametrize("layout", ["A.T view", "B.T view", "A korak 2", "B offset", "oba view"])
def test_noncontiguous_inputs(layout):
    BM, BN, BK = TILES[0]
    M, N, K = BM + 3, BN + 5, BK + 7
    a, b = rnd(M, K, seed=3), rnd(K, N, seed=4)
    if layout in ("A.T view", "oba view"):
        a = rnd(K, M, seed=3).T                        # strides (1, M)
    if layout in ("B.T view", "oba view"):
        b = rnd(N, K, seed=4).T
    if layout == "A korak 2":
        a = rnd(M, 2 * K, seed=3)[:, ::2]              # stride po K = 2
    if layout == "B offset":
        b = rnd(K + 3, N, seed=4)[3:]                  # storage_offset != 0
    assert not (a.is_contiguous() and b.is_contiguous()) or layout == "B offset"
    check(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)


# ---------------------------------------------------------------- degenerisani i pogrešni ulazi
@pytest.mark.parametrize("M,N,K", [(0, 5, 3), (4, 0, 3), (4, 5, 0)])
def test_zero_size_dims(M, N, K):
    c = matmul(rnd(M, K), rnd(K, N))
    assert c.shape == (M, N)
    assert (c == 0).all()                              # K = 0: prazna suma = 0


def test_shape_mismatch_raises():
    with pytest.raises(AssertionError):
        matmul(rnd(4, 5), rnd(6, 3))


# ---------------------------------------------------------------- specijalne vrednosti
def test_nan_inf_stay_local():
    """NaN/inf u ulazu sme da pokvari samo svoj red/kolonu; maskiranje ne sme da ih "prenese" dalje."""
    BM, BN, BK = TILES[0]
    M, N, K = BM + 1, BN + 1, BK + 1                  # oblik sa maskama u sva tri pravca
    a, b = rnd(M, K, seed=5), rnd(K, N, seed=6)
    a[2, K - 1] = float("nan")                         # NaN baš u K-repu (poslednja, maskirana iteracija)
    b[0, N - 1] = float("inf")                         # inf u poslednjoj koloni (ivični tile po N)
    c = matmul(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
    bad = ~torch.isfinite(c)
    exp = torch.zeros_like(bad)
    exp[2, :] = True
    exp[:, N - 1] = True
    assert torch.equal(bad, exp)


def test_zeros_and_identity_exact():
    BM, BN, BK = TILES[0]
    n = BM + 1
    a = rnd(n, n, seed=7)
    eye = torch.eye(n, device=DEV)
    assert torch.equal(matmul(a, eye, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK), a)          # x·1 + 0 je tačno
    assert (matmul(torch.zeros(n, n, device=DEV), a, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK) == 0).all()


def test_deterministic_bitwise():
    BM, BN, BK = TILES[0]
    a, b = rnd(2 * BM + 1, 3 * BK, seed=8), rnd(3 * BK, BN + 7, seed=9)
    c1 = matmul(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
    c2 = matmul(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
    assert torch.equal(c1, c2)


def test_upcast_matches_fp16_path():
    BM, BN, BK = TILES[0]
    a, b = rnd(BM + 1, BK + 3, dtype=torch.float16, seed=10), rnd(BK + 3, BN + 1, dtype=torch.float16, seed=11)
    check(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, upcast=True)


def poisoned(rows, cols, pad, seed, dtype=torch.float32):
    """Matrica rows×cols kao VIEW u veći bafer okružen NaN-ovima ("guard band").
    Svako čitanje van logičkih granica (zaboravljena maska) pokupi NaN, a NaN·0 = NaN, pa se vidi u izlazu."""
    big = torch.full((rows + 2 * pad, cols + 2 * pad), float("nan"), dtype=dtype, device=DEV)
    big[pad:pad + rows, pad:pad + cols] = rnd(rows, cols, dtype=dtype, seed=seed)
    return big[pad:pad + rows, pad:pad + cols]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_masks_never_read_outside(dtype):
    BM, BN, BK = TILES[0]
    M, N, K = BM + 1, BN + 1, BK + 1                  # svaka osa ima rep
    pad = max(BM, BN, BK)
    a, b = poisoned(M, K, pad, 12, dtype), poisoned(K, N, pad, 13, dtype)
    c = check(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
    assert torch.isfinite(c).all()


@pytest.mark.parametrize("K", [64, 1000])
def test_median_error_regression_fp32(K):
    """Druga linija odbrane (Pitanje 5): na randn podacima (srednja 0, generišemo ih mi) ispravan FP32
    matmul ima median greške ~0,1–0,25 u, nezavisno od K. Prag 10 u: ~40x rezerve naviše,
    a tihi gubitak preciznosti (BF16/TF32 ulazi, FP16 akumulator) daje stotine do hiljade u."""
    BM, BN, BK = TILES[0]
    a, b = rnd(200, K, seed=20), rnd(K, 130, seed=21)
    c = matmul(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
    ref = (a.double() @ b.double()).cpu().numpy()
    s = (a.double().abs() @ b.double().abs()).cpu().numpy()
    assert median_error_u(c.cpu().numpy(), ref, s) < 10
