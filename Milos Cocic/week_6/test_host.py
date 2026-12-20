import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from host_alat import POGLED, Snimi, Uzorkuj, deo_modela, ime, ponovi
from referenca import ucitaj


def test_ponavljanje_daje_isti_izlaz_i_norm_ima_6_operatora():
    m, ids = ucitaj(True)
    L = m.config.num_hidden_layers
    with torch.no_grad():
        with Snimi() as a: z = m(input_ids=ids[None, :8], use_cache=False).logits
        assert torch.equal(ponovi(a.niz).reshape(z.shape), z)
        orig = LlamaRMSNorm.forward
        try:
            LlamaRMSNorm.forward = lambda self, x: x
            with Snimi() as b: m(input_ids=ids[None, :8], use_cache=False)
        finally:
            LlamaRMSNorm.forward = orig
    n = lambda s: sum(ime(f) not in POGLED for f, *_ in s.niz)
    assert n(a) - n(b) == 6 * (2 * L + 1)


def test_deo_modela_bira_najuzi():
    assert deo_modela([("x/module.py", "Module._call_impl"), ("m.py", "LlamaRMSNorm.forward"), ("m.py", "LlamaDecoderLayer.forward")]) == "RMSNorm"
    assert deo_modela([("a/cache_utils.py", "DynamicLayer.update"), ("m.py", "LlamaAttention.forward")]) == "KV kes"
    assert deo_modela([("m.py", "LlamaModel.forward")]).startswith("ostalo")


def test_poznato_ogranicenje_samplera():
    x = torch.ones(3000)
    def operator_(): return x * x * x * x * x * x * x * x
    def prazna(): return None
    def petlja():
        for _ in range(60000): operator_(); prazna()
    with Uzorkuj() as u:
        u.ukljuceno = True; petlja(); u.ukljuceno = False
    n = sum(u.list.values())
    assert sum(v for k, v in u.list.items() if k.endswith("operator_")) / n < 0.5      # vreme je otislo na drugu funkciju
