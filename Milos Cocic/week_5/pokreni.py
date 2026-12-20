"""Pokreni model sa zakucanim verzijama: generisanje teksta (greedy, sa KV cache-om).

  python pokreni.py --tekst "The capital of France is" --n 20 --dtype fp16
  python pokreni.py --proba            mala nasumicna verzija, bez mreze i GPU-a
"""
import argparse, time, warnings
from importlib.metadata import version
import torch
from referenca import REPO, REV, ucitaj

p = argparse.ArgumentParser()
p.add_argument("--tekst", default="The capital of France is")
p.add_argument("--n", type=int, default=20)
p.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
p.add_argument("--proba", action="store_true")
a = p.parse_args()
for paket, trazeno in (("torch", "2.14.1"), ("transformers", "5.27.1")):
    if version(paket).split("+")[0] != trazeno:
        warnings.warn(f"{paket} {version(paket)}, a referenca je napravljena sa {trazeno}: prvo pokreni test_model.py")
dev = "cuda" if torch.cuda.is_available() and not a.proba else "cpu"
dt = dict(fp32=torch.float32, fp16=torch.float16)[a.dtype]
if a.proba:
    m, tok, ids = ucitaj(True)[0], None, torch.arange(1, 9)[None]
    f = m.model.rotary_emb.inv_freq.clone()
    m = m.to(dt)
    m.model.rotary_emb.inv_freq = f                      # RoPE frekvencije ostaju FP32
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=dt).eval().to(dev)
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    ids = tok(a.tekst, return_tensors="pt").input_ids.to(dev)
novi, t = [], time.perf_counter()
with torch.no_grad():
    o = m(input_ids=ids, use_cache=True)
    for i in range(a.n):
        if not o.logits[:, -1].isfinite().all():
            raise SystemExit(f"NaN/Inf u logitima, korak {i}")
        s = o.logits[:, -1:].argmax(-1)
        novi.append(s.item())
        if i + 1 < a.n:
            o = m(input_ids=s, cache=o.past_key_values, use_cache=True)
print(f"model {REPO if tok else 'nasumican (proba)'} | {dev} {a.dtype} | {a.n} tokena za {time.perf_counter() - t:.2f} s (sa prvim pozivom, nije benchmark)")
print("tokeni:", novi)
if tok:
    print("tekst :", a.tekst + tok.decode(novi))
