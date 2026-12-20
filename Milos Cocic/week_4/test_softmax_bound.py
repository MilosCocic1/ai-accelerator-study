"""Test orakla: softmax_bound mora biti ZDRAV (ne obara ispravan kod) i OSETLJIV (obara bug)."""
import numpy as np, pytest
from numerika import U16, softmax_fp, softmax_ref64, softmax_bound
rng = np.random.default_rng(1)

@pytest.mark.parametrize("n", [1, 2, 7, 31, 33, 781, 4096])
@pytest.mark.parametrize("ops", [0, 1, 20, 200, 1e4])
@pytest.mark.parametrize("pomeraj", [0, 1e3, -1e3])
def test_zdrav(n, ops, pomeraj):
    x = (rng.standard_normal((32, n)) * ops + pomeraj).astype(np.float32)
    r, b = softmax_ref64(x), softmax_bound(x)
    e = np.exp(x - x.max(-1, keepdims=True))
    for g in (softmax_fp(x), e / e.sum(-1, keepdims=True)):      # sekvencijalna i pairwise suma
        assert (np.abs(g - r) <= b).all()

@pytest.mark.parametrize("n", [7, 781, 4096])
def test_zdrav_fp16_izlaz(n):
    x = (rng.standard_normal((32, n)) * 5).astype(np.float16)
    g = softmax_fp(x, np.float32).astype(np.float16)
    assert (np.abs(g - softmax_ref64(x)) <= softmax_bound(x, out_u=U16)).all()

def pada(g, x, **k): return bool((np.abs(g - softmax_ref64(x)) > softmax_bound(x, **k)).any())

def test_hvata_fp16_racun():
    x = rng.standard_normal((32, 781)).astype(np.float16)
    assert pada(softmax_fp(x, np.float16), x, out_u=U16)

def test_hvata_pogresnu_masku():          # rep dopunjen nulama umesto -inf ulazi u imenilac
    x = rng.standard_normal((32, 781)).astype(np.float32)
    p = np.concatenate([x, np.zeros((32, 1024 - 781), np.float32)], 1)
    assert pada(softmax_fp(p)[:, :781], x)

def test_hvata_bf16_ulaz():
    x = rng.standard_normal((32, 781)).astype(np.float32)
    y = (x.view(np.uint32) & 0xFFFF0000).view(np.float32)
    assert pada(softmax_fp(y), x)

def _razmak(n=20000):                     # dva elementa na razmaku 64-87: najgori slucaj za zaokruzivanje u exp
    m = rng.uniform(0, 1, n)
    return np.stack([m, -rng.uniform(64, 86, n)], 1).astype(np.float32)

def test_zdrav_za_triton_exp():
    from numerika import exp_triton
    x = _razmak(); assert not pada(softmax_fp(x, exp=exp_triton), x)

def test_stara_granica_nije_bila_zdrava():
    """Granica iz Oblasti 2 (exp_slope=0) pretpostavlja exp sa stalnom greskom u ulp i obara ISPRAVAN Triton exp."""
    from numerika import exp_triton
    x = _razmak(); assert pada(softmax_fp(x, exp=exp_triton), x, exp_slope=0.0)
