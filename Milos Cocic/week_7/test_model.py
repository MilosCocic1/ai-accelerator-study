"""Nedelja 5: testovi celog modela. T4 + prave tezine; bez GPU-a (ili W5_PROBA=1) mala nasumicna verzija na CPU-u.

  python -m pytest -q test_model.py            W5_DTYPE=fp16 za FP16
"""
import json, os
import pytest, torch
from metrike_t import mere
from referenca import REPO, REV, slojevi, ucitaj

PROBA = os.environ.get("W5_PROBA") == "1" or not torch.cuda.is_available()
DEV = "cpu" if PROBA else "cuda"
FP16 = os.environ.get("W5_DTYPE") == "fp16"
DT = torch.float16 if FP16 else torch.float32
TOL = 3e-2 if FP16 else 2e-5                                # iz Oblasti 3, zapisano pre merenja
D = "referenca_proba" if PROBA else "../week_5/referenca"    # jedina izmena prema Nedelji 5


@pytest.fixture(scope="module")
def m():
    if PROBA:
        mm = ucitaj(True)[0]
        f = mm.model.rotary_emb.inv_freq.clone()
        mm = mm.to(DT); mm.model.rotary_emb.inv_freq = f    # RoPE frekvencije ostaju FP32
        return mm
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=DT).eval().cuda()


@pytest.fixture(scope="module")
def ids():
    return torch.load(f"{D}/ulazi.pt", weights_only=True)["prozori"].to(DEV)


@torch.no_grad()
def logiti(m, x, **kw):
    return m(input_ids=x, use_cache=False, **kw).logits


def rel(a, b):
    return mere(a, b)["rel"]


def test_slojevi_i_logiti_prema_golden(m):
    G = torch.load(f"{D}/golden.pt", weights_only=True)
    g = torch.load(f"{D}/ulazi.pt", weights_only=True)["golden"].to(DEV)
    h, z = slojevi(m, g)
    assert max(rel(a, b) for a, b in zip(h, G["slojevi"])) < TOL
    assert max(mere(a, b)["kanal_max"] for a, b in zip(h, G["slojevi"])) < TOL      # vidi i male kanale (Pitanje 3)
    assert rel(z[:, -G["logiti"].shape[1]:], G["logiti"]) < TOL


@pytest.mark.parametrize("S", [1, 2, 7, 63, 64, 65, 255, 257, 511])
def test_kratak_ulaz_je_prefiks_dugog(m, ids, S):           # kauzalnost: kasniji tokeni ne smeju da uticu na ranije
    dug = logiti(m, ids[:1])
    assert rel(logiti(m, ids[:1, :S]), dug[:, :S]) < TOL


def test_duga_sekvenca(m, ids):
    z = logiti(m, ids[:4].reshape(1, -1))                   # 2048 tokena
    assert z.isfinite().all() and rel(z[:, :512], logiti(m, ids[:1])) < TOL


@pytest.mark.parametrize("B", [2, 3, 8])
def test_batch_kao_pojedinacno(m, ids, B):
    z = logiti(m, ids[:B, :100])
    for i in range(B):
        assert rel(z[i], logiti(m, ids[i:i + 1, :100])[0]) < TOL


@pytest.mark.parametrize("strana", ["levo", "desno"])
def test_padding_sa_maskom(m, ids, strana):
    S, P = 50, 14
    pad, kraj = torch.zeros(1, P, dtype=ids.dtype, device=DEV), ids[:1, :S]
    x = torch.cat([pad, kraj] if strana == "levo" else [kraj, pad], 1)
    mask = (torch.arange(S + P, device=DEV) >= P if strana == "levo" else torch.arange(S + P, device=DEV) < S)[None].long()
    deo = slice(P, None) if strana == "levo" else slice(0, S)
    cilj = logiti(m, kraj)
    assert rel(logiti(m, x, attention_mask=mask)[:, deo], cilj) < TOL
    if strana == "levo":                                    # orakl: bez maske MORA da se vidi razlika
        assert rel(logiti(m, x)[:, deo], cilj) > TOL


@torch.no_grad()
def test_decode_sa_kesom_kao_prefill(m, ids):
    ceo = logiti(m, ids[:1, :80])
    o = m(input_ids=ids[:1, :64], use_cache=True)
    izl = [o.logits[:, -1]]
    for t in range(64, 79):
        o = m(input_ids=ids[:1, t:t + 1], cache=o.past_key_values, use_cache=True)
        izl.append(o.logits[:, -1])
    assert rel(torch.stack(izl, 1), ceo[:, 63:79]) < TOL


@torch.no_grad()
def test_nan_se_vidi_na_izlazu(m, ids):
    e = m.get_input_embeddings()(ids[:1, :32]).clone()
    e[0, 20, 5] = float("nan")
    z = m(inputs_embeds=e, use_cache=False).logits[0]
    los = z.isnan().any(-1).cpu()
    print("\nNaN u tokenu 20; tokeni sa NaN na izlazu:", los.nonzero().flatten().tolist())
    with open("nan_rezultat.json", "w") as f:
        json.dump(dict(uredjaj=DEV, dtype=str(DT), nan_tokeni=los.nonzero().flatten().tolist()), f)
    assert los[20:].all()                                   # ne sme da se sakrije; ranije tokene samo belezimo


def test_dtype_i_rope(m):
    assert {p.dtype for p in m.parameters()} == {DT}
    assert m.model.rotary_emb.inv_freq.dtype == torch.float32
