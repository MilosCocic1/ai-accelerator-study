"""Testovi za norm_triton (LayerNorm, RMSNorm). Referenca FP64; CPU interpreter ili pravi GPU."""
import os, torch
ON_GPU = torch.cuda.is_available()
if not ON_GPU:
    os.environ["TRITON_INTERPRET"] = "1"
import numpy as np, pytest
from norm_triton import layer_norm, rms_norm, norm_kernel
from numerika import U16, U32, norm_ref64, norm_bound, var_naive, var_two_pass, var_welford
DEV = "cuda" if ON_GPU else "cpu"
F = {"ln": (layer_norm, True), "rms": (rms_norm, False)}

def rnd(M, N, s=1.0, pomeraj=0.0, dtype=torch.float32, seed=0):
    return (torch.randn(M, N, generator=torch.Generator().manual_seed(seed)) * s + pomeraj).to(dtype).to(DEV)

def check(x, ime, eps=1e-5, **kw):
    f, c = F[ime]; y = f(x, eps=eps, **kw); xn = x.double().cpu().numpy()
    assert y.dtype == x.dtype and y.shape == x.shape
    b = norm_bound(xn, eps, c, out_u=U16 if x.dtype == torch.float16 else None)
    d = np.abs(y.double().cpu().numpy() - norm_ref64(xn, eps, c))
    assert (d <= b).all(), f"max greška/granica {np.nanmax(d / b):.2f}"

par = pytest.mark.parametrize
@par("ime", F)
@par("N", [1, 2, 15, 16, 17, 33, 127, 781, 1024, 1025, 4097])
@par("dtype", [torch.float32, torch.float16])
def test_ivicne_sirine(ime, N, dtype): check(rnd(5, N, pomeraj=0.5, dtype=dtype), ime)

@par("ime", F)
@par("s", [0.0, 1e-18, 1e-3, 1.0, 1e3, 1e15])
@par("pomeraj", [0.0, 1.0, 1e3])
def test_skala_i_pomeraj(ime, s, pomeraj): check(rnd(4, 781, s, pomeraj), ime)

@par("ime", F)
def test_fp16_kvadrat_ne_sme_preko_opsega(ime):        # 300² = 90 000 > 65 504
    check(rnd(4, 781, 300.0, dtype=torch.float16), ime)
    check(torch.full((2, 4096), 300.0, dtype=torch.float16, device=DEV), ime)

@par("ime", F)
@par("M", [1, 319, 321])
def test_broj_redova(ime, M): check(rnd(M, 37, pomeraj=2.0), ime)

@par("ime", F)
def test_nekontinualan(ime):
    b = rnd(70, 70, pomeraj=1.0)
    for v in (b.T, b[:, ::2], b[3:20, 5:42]): check(v, ime)

@par("ime", F)
@par("N", [1, 33, 781])
def test_guard_band(ime, N):
    b = torch.full((9, N + 64), float("nan"), device=DEV); b[2:7, 32:32 + N] = rnd(5, N, pomeraj=1.0); check(b[2:7, 32:32 + N], ime)

@par("center", [True, False])
def test_upis_van_granica(center):
    x = rnd(4, 33); y = torch.full((4, 80), 7.0, device=DEV)
    norm_kernel[(4,)](x, y, 33, 1, 80, 4, 33, 1e-5, CENTER=center, BLOCK=64); assert (y[:, 33:] == 7.0).all()

@par("ime", F)
def test_konstantan_red_i_prazno(ime):
    assert torch.isfinite(F[ime][0](torch.full((2, 100), 0.1, device=DEV))).all()
    assert F[ime][0](torch.empty(0, 5, device=DEV)).shape == (0, 5) and F[ime][0](torch.empty(5, 0, device=DEV)).shape == (5, 0)

def test_kao_pytorch():
    x = rnd(8, 781, 2.0, 3.0)
    assert torch.allclose(layer_norm(x), torch.nn.functional.layer_norm(x, (781,)), atol=2e-6)
    assert torch.allclose(rms_norm(x), torch.nn.functional.rms_norm(x, (781,), eps=1e-6), atol=2e-6)

@par("ime", F)
def test_median(ime):
    x = rnd(32, 1024); xn = x.double().cpu().numpy(); r = norm_ref64(xn, 1e-5, F[ime][1])
    assert np.median(np.abs(F[ime][0](x, eps=1e-5).double().cpu().numpy() - r) / np.abs(r)) / U32 < 4

def test_varijanse_orakl():
    x = np.random.default_rng(0).standard_normal((50, 1024)) + 1e3; x = x.astype(np.float32); r = x.astype(np.float64).var(-1)
    e = lambda f: np.median(np.abs(f(x) - r) / r)
    assert e(var_naive) > 100 * e(var_two_pass) and e(var_welford) < 1e-3
