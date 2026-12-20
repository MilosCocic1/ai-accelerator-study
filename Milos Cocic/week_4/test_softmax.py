"""Testovi za softmax_triton. CPU: Triton interpreter. GPU: pravi kernel. Referenca: FP64 (numerika.py)."""
import os, torch
ON_GPU = torch.cuda.is_available()
if not ON_GPU:
    os.environ["TRITON_INTERPRET"] = "1"
import numpy as np, pytest
from softmax_triton import softmax, MAX_BLOCK
from numerika import U16, U32, softmax_bound, softmax_ref64

DEV = "cuda" if ON_GPU else "cpu"
DT = [torch.float32, torch.float16]

def rnd(M, N, ops=3.0, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(M, N, generator=g) * ops).to(dtype).to(DEV)

def check(x, **kw):
    y = softmax(x, **kw); xn = x.double().cpu().numpy()
    b = softmax_bound(xn, out_u=U16 if x.dtype == torch.float16 else None)
    assert y.dtype == x.dtype and y.shape == x.shape
    d = np.abs(y.double().cpu().numpy() - softmax_ref64(xn))
    assert (d <= b).all(), f"max greška/granica {(d / b).max():.2f}"

@pytest.mark.parametrize("N", [1, 2, 15, 16, 17, 31, 33, 127, 781, 1024, 1025, 4097])
@pytest.mark.parametrize("dtype", DT)
def test_ivicne_sirine(N, dtype): check(rnd(5, N, dtype=dtype))

@pytest.mark.parametrize("M", [1, 3, 319, 320, 321])
def test_broj_redova(M): check(rnd(M, 37))

@pytest.mark.parametrize("P", [1, 2, 7])
def test_svi_redovi_obradjeni(P): check(rnd(13, 33), num_programs=P)

@pytest.mark.parametrize("ops", [0.0, 1.0, 20.0, 200.0, 1e4])
@pytest.mark.parametrize("pomeraj", [0.0, 1e3, -1e3])
def test_opseg_i_pomeraj(ops, pomeraj): check(rnd(4, 781, ops) + pomeraj)

def test_blagi_ulazi_fp16(): check(rnd(4, 4096, 1.0, torch.float16)); check(torch.zeros(2, 20000, dtype=torch.float16, device=DEV))

@pytest.mark.parametrize("raspored", ["transponovan", "svaka_druga_kolona", "isecak"])
def test_nekontinualan(raspored):
    b = rnd(70, 70)
    check({"transponovan": b.T, "svaka_druga_kolona": b[:, ::2], "isecak": b[3:20, 5:42]}[raspored])

@pytest.mark.parametrize("N", [1, 33, 127, 781])
def test_guard_band(N):
    """NaN oko ulaza: ako kernel pročita išta van reda, NaN ulazi u sumu i kvari ceo red."""
    b = torch.full((9, N + 64), float("nan"), device=DEV); b[2:7, 32:32 + N] = rnd(5, N); check(b[2:7, 32:32 + N])

def test_upis_van_granica():
    """Kernel direktno upisuje u bafer sa stražom iza svakog reda."""
    from softmax_triton import softmax_kernel
    x = rnd(4, 33); y = torch.full((4, 80), 7.0, device=DEV)
    softmax_kernel[(4,)](x, y, 33, 1, 80, 4, 33, BLOCK=64)
    assert (y[:, 33:] == 7.0).all()

@pytest.mark.parametrize("M,N", [(0, 5), (5, 0), (0, 0)])
def test_prazno(M, N): assert softmax(torch.empty(M, N, device=DEV)).shape == (M, N)

def test_specijalne_vrednosti():
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([[0., 1., 2.], [-inf, 0., 0.], [nan, 0., 1.], [inf, 0., 1.], [-inf] * 3, [0., 1., 2.]], device=DEV)
    y, t = softmax(x), torch.softmax(x, -1)
    assert torch.equal(torch.isnan(y), torch.isnan(t))                  # isto ponašanje kao PyTorch
    assert torch.equal(y[0], y[5]) and y[1, 0] == 0                     # loš red ne kvari susede; -inf = maska
    assert torch.isnan(y[2:5]).all()

def test_previse_sirok():
    with pytest.raises(ValueError): softmax(torch.zeros(1, MAX_BLOCK + 1, device=DEV))

@pytest.mark.parametrize("N", [64, 1024, 4096])
def test_median_greske(N):
    """Osetljiva provera: granica je za velika N 100x šira od greške, pa pratimo i median (relativno, u)."""
    x = rnd(32, N, 1.0); r = softmax_ref64(x.double().cpu().numpy())
    assert np.median(np.abs(softmax(x).double().cpu().numpy() - r) / r) / U32 < 4.0
