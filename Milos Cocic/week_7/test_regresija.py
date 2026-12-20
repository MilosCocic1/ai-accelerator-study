"""Trajne kapije za fused normu. Broj kernela umesto vremena: ne zavisi od hosta, takta ni sesije.

  python -m pytest -q test_regresija.py         T4: i broj kernela; bez GPU-a: samo provera dtype-a
"""
import pytest, torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import norma
from o2_alat import kopija, ucitaj_model

GPU = torch.cuda.is_available()
KERNELA = dict(fp32=852, fp16=854)                          # torch 2.14.1, transformers 5.27.1; posle nadogradnje ponovo utvrditi


def nespojive(m):
    """Norme cija tezina nema dtype modela: za njih PyTorch cutke napusti spojen kernel (layer_norm.cpp:346)."""
    dt = m.get_input_embeddings().weight.dtype
    return [n for n, q in m.named_modules() if isinstance(q, LlamaRMSNorm) and q.weight.dtype != dt]


@pytest.fixture(scope="module", params=["fp32", "fp16"])
def dm(request):
    return request.param, ucitaj_model(request.param, not GPU, "cuda" if GPU else "cpu")


def test_tezine_norme_imaju_dtype_modela(dm):
    d, m = dm
    assert not nespojive(m)
    if d == "fp16":                                         # mutant: jedna norma ostane u FP32; provera mora da je vidi
        q = m.model.norm; stara = q.weight.data
        q.weight.data = stara.float()
        try: assert nespojive(m) == ["model.norm"]
        finally: q.weight.data = stara


@pytest.mark.skipif(not GPU, reason="⚠️ broj kernela trazi CUDA")
@torch.no_grad()
def test_broj_kernela_po_decode_koraku(dm):
    import trace_map
    d, m = dm
    ids = torch.arange(100, 357, device="cuda")[None]
    kes = m(input_ids=ids[:, :256], use_cache=True, logits_to_keep=1).cache
    with norma.verzija("fused"):
        _, s, _ = trace_map.profile_callable(lambda: m(input_ids=ids[:, 256:], cache=kopija(kes), use_cache=True).logits,
                                             warmup=3, steps=1, trace_path="regresija_trace.json", record_shapes=False)
    assert s.n_kernels == KERNELA[d]
