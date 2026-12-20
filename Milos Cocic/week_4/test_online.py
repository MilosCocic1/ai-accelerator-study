"""Testovi za online softmax (tile po tile) i za spajanje stanja. Referenca FP64."""
import os, torch
ON_GPU = torch.cuda.is_available()
if not ON_GPU:
    os.environ["TRITON_INTERPRET"] = "1"
import numpy as np, pytest
from softmax_triton import softmax, softmax_online, softmax_online_kernel
from numerika import U16, U32, softmax_bound, softmax_ref64, merge_softmax, merge_var
DEV = "cuda" if ON_GPU else "cpu"
par = pytest.mark.parametrize
B = 256

def rnd(M, N, s=1.0, p=0.0, dtype=torch.float32, seed=0):
    return (torch.randn(M, N, generator=torch.Generator().manual_seed(seed)) * s + p).to(dtype).to(DEV)

def check(x, block=B, **kw):
    y = softmax_online(x, block=block, **kw); xn = x.double().cpu().numpy()
    b = softmax_bound(xn, out_u=U16 if x.dtype == torch.float16 else None, merges=-(-x.shape[1] // block))
    d = np.abs(y.double().cpu().numpy() - softmax_ref64(xn)); assert (d <= b).all(), f"max greška/granica {np.nanmax(d / b):.2f}"

@par("N", [1, B - 1, B, B + 1, 2 * B + 1, 781, 5 * B, 4099])
@par("dtype", [torch.float32, torch.float16])
def test_granice_tile_a(N, dtype): check(rnd(5, N, dtype=dtype))

@par("block", [16, 64, 1024])
def test_velicina_tile_a_ne_menja_rezultat(block): check(rnd(3, 1000), block=block)

def test_sirok_red(): check(rnd(2, 70_001), block=4096)

@par("s", [0.0, 1.0, 20.0, 200.0])
@par("p", [0.0, 1e3, -1e3])
def test_opseg_i_pomeraj(s, p): check(rnd(4, 781, s, p))

@par("smer", [1, -1])
def test_max_se_menja_u_svakom_tile_u(smer):
    """Rastući red: max raste u svakom tile-u, pa se staro stanje svaki put preskalira. Opadajući: nikad."""
    check(torch.linspace(-40, 40, 2000, device=DEV)[None].flip(-1) if smer < 0 else torch.linspace(-40, 40, 2000, device=DEV)[None])

@par("gde", [(0, B), (B, 2 * B), (2 * B, 3 * B), (10, 3 * B - 1)])
def test_ceo_tile_minus_inf(gde):
    """Kauzalna maska: ceo tile može biti -inf iako red ima validne elemente."""
    x = rnd(2, 3 * B); x[:, gde[0]:gde[1]] = -float("inf"); y = softmax_online(x, block=B)
    assert torch.isfinite(y).all() and torch.allclose(y, torch.softmax(x, -1), atol=1e-6)

def test_specijalne_kao_pytorch():
    inf = float("inf"); x = rnd(4, 3 * B); x[0] = -inf; x[1, 300] = float("nan"); x[2, 300] = inf
    assert torch.equal(torch.isnan(softmax_online(x, block=B)), torch.isnan(torch.softmax(x, -1)))

def test_nekontinualan_i_redovi():
    b = rnd(330, 600); check(b.T[:20]); check(b[:7, ::2]); check(b); check(b[:13], num_programs=7)

def test_guard_band():
    b = torch.full((9, 781 + 64), float("nan"), device=DEV); b[2:7, 32:813] = rnd(5, 781); check(b[2:7, 32:813])
    x = rnd(4, 300); y = torch.full((4, 600), 7.0, device=DEV)
    softmax_online_kernel[(4,)](x, y, 300, 1, 600, 4, 300, BLOCK=B); assert (y[:, 300:] == 7).all()

def test_median():
    x = rnd(16, 4096); r = softmax_ref64(x.double().cpu().numpy())
    assert np.median(np.abs(softmax_online(x, block=B).double().cpu().numpy() - r) / r) / U32 < 4

def test_prazno(): assert softmax_online(torch.empty(0, 5, device=DEV)).shape == (0, 5) and softmax_online(torch.empty(5, 0, device=DEV)).shape == (5, 0)

def test_spajanje_je_asocijativno_i_tacno():
    z = np.random.default_rng(0).standard_normal(1000) * 5 + 100; d = np.split(z, [10, 300, 301])
    st = [(p.max(), np.exp(p - p.max()).sum()) for p in d]; sv = [(len(p), p.mean(), ((p - p.mean()) ** 2).sum()) for p in d]
    for f, S, ref in ((merge_softmax, st, (z.max(), np.exp(z - z.max()).sum())), (merge_var, sv, (1000, z.mean(), z.var() * 1000))):
        a = f(f(f(S[0], S[1]), S[2]), S[3]); b = f(f(S[0], S[1]), f(S[2], S[3])); c = f(S[3], f(S[2], f(S[1], S[0])))
        for q in (a, b, c): np.testing.assert_allclose(q, ref, rtol=1e-12)
