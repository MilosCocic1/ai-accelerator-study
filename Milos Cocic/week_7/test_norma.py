"""Testovi PREKIDACA (CPU, mala nasumicna verzija). Numericka tacnost dolazi u Oblasti 3."""
import pytest, torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import norma
from referenca import ucitaj


@pytest.fixture(scope="module")
def mi():
    m, ids = ucitaj(True)
    g = torch.Generator().manual_seed(0)
    for q in m.modules():                                   # podrazumevane tezine su sve 1 i sakrile bi gresku
        if isinstance(q, LlamaRMSNorm): q.weight.data = 0.5 + torch.rand(q.weight.shape, generator=g)
    return m, ids[None, :16]


@torch.no_grad()
def logiti(mi):
    return mi[0](input_ids=mi[1], use_cache=False).logits


def test_podrazumevano_je_original():
    assert norma.trenutna() == "original" and LlamaRMSNorm.forward is norma.ORIGINAL


def test_posle_iskljucivanja_bit_identicno(mi):
    a = logiti(mi)
    with norma.verzija("fused"): logiti(mi)
    assert LlamaRMSNorm.forward is norma.ORIGINAL and torch.equal(logiti(mi), a)


def test_vraca_se_i_posle_greske():
    with pytest.raises(RuntimeError):
        with norma.verzija("fused"): raise RuntimeError
    assert norma.trenutna() == "original"


def test_sve_norme_su_zamenjene_i_dobijaju_eps_i_tezinu(mi, monkeypatch):
    poz, pravi = [], F.rms_norm
    monkeypatch.setattr(F, "rms_norm", lambda x, s, w=None, eps=None: (poz.append((s, w, eps)), pravi(x, s, w, eps))[1])
    logiti(mi); assert not poz                              # original ne koristi F.rms_norm
    with norma.verzija("fused"): logiti(mi)
    norme = [q for q in mi[0].modules() if isinstance(q, LlamaRMSNorm)]
    assert len(poz) == len(norme) == 2 * mi[0].config.num_hidden_layers + 1
    assert {id(w) for _, w, _ in poz} == {id(q.weight) for q in norme}
    assert all(s == (576,) and e == mi[0].config.rms_norm_eps for s, _, e in poz)


def test_nepoznata_verzija():
    with pytest.raises(KeyError): norma.postavi("brza")
    assert norma.trenutna() == "original"


@torch.no_grad()
def test_poznato_ogranicenje_compile_ne_vidi_prekidac():
    """Ako ovo jednom padne, PyTorch je poceo da prati promenu i odvojene kompilacije vise nisu potrebne."""
    from torch._dynamo.testing import CompileCounterWithBackend
    n, x, b = LlamaRMSNorm(576, 1e-5), torch.randn(1, 4, 576), CompileCounterWithBackend("eager")
    def korak(x): return n(x)
    c = torch.compile(korak, backend=b)
    c(x)
    with norma.verzija("fused"): c(x)
    assert len(b.graphs) == 1 and not any("rms_norm" in str(k.target) for k in b.graphs[0].graph.nodes)
