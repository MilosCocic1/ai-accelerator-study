"""Sama norma prema FP64, na T4 ako postoji, inace na CPU-u."""
import pytest, torch
import norma
from mutanti import MUTANTI, privremeno
from tacnost import GRANICA, N, greska_u, napravi, ulazi

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = {"fp32": torch.float32, "fp16": torch.float16}


@pytest.mark.parametrize("d", DT)
@pytest.mark.parametrize("v", norma.VERZIJE)
@pytest.mark.parametrize("u", ulazi(torch.float32, "cpu"))
def test_prema_fp64(v, d, u):
    with norma.verzija(v): e = greska_u(napravi(DT[d], DEV), ulazi(DT[d], DEV)[u])
    assert e <= GRANICA[v, DT[d]]


@pytest.mark.parametrize("d", DT)
def test_nule_i_nan(d):
    n, x = napravi(DT[d], DEV), ulazi(DT[d], DEV)["batch"]
    with norma.verzija("fused"), torch.no_grad():
        assert (n(torch.zeros_like(x)) == 0).all()
        y = x.clone(); y[1, 5, 3] = float("nan"); z = n(y)
        assert z[1, 5].isnan().all()                              # NaN pokvari svoj token...
        z[1, 5] = 0; assert z.isfinite().all()                    # ...i nijedan drugi


@pytest.mark.parametrize("mutant,d", [(m, d) for m in MUTANTI for d in DT if (m, d) != ("akum_fp16", "fp32")])
def test_mutant_mora_da_padne(mutant, d):
    n = napravi(DT[d], DEV)
    with privremeno(MUTANTI[mutant]):
        losi = [k for k, x in ulazi(DT[d], DEV).items() if greska_u(n, x) > GRANICA["fused", DT[d]]]
    assert losi


def test_fp16_akumulacija_pada_tiho():
    n, x = napravi(torch.float16, DEV), ulazi(torch.float16, DEV)["19 453 u jednom kanalu"]
    with privremeno(MUTANTI["akum_fp16"]), torch.no_grad(): z = n(x)
    assert z.isfinite().all() and (z[0, 0] == 0).all()            # isfinite prolazi, a ceo token je nula
