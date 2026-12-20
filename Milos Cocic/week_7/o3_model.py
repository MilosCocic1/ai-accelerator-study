"""Oblast 3: ceo model, stara i nova norma, prema zakljucanoj referenci. Tolerancije iz Nedelje 5, NEPROMENJENE. Vreme se ne meri.

  python o3_model.py            T4 -> o3_model.json
  python o3_model.py --proba    CPU: proverava KOD
"""
import json, os, subprocess, sys
import torch
import norma
from metrika import nll_po_tokenu, perplexity
from metrike_t import mere
from mutanti import MUTANTI, privremeno
from o2_alat import ucitaj_model
from referenca import slojevi

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, D, N_P = ("cpu", "referenca_proba", 2) if PROBA else ("cuda", "../week_5/referenca", 40)
TOL, TOL_PPL = dict(fp32=2e-5, fp16=3e-2), dict(fp32=1e-5, fp16=5e-3)
if PROBA and not os.path.exists(f"{D}/meta.json"):
    subprocess.run([sys.executable, "referenca.py", "--proba"], check=True, stdout=subprocess.DEVNULL)
u, G, NLL = (torch.load(f"{D}/{f}.pt", weights_only=True) for f in ("ulazi", "golden", "nll"))


@torch.no_grad()
def proveri(m, d):
    g, zl, w = u["golden"].to(DEV), G["logiti"], u["prozori"].to(DEV)
    h, z = slojevi(m, g)
    q = [mere(a, b) for a, b in zip(h, G["slojevi"])]
    r = dict(sloj=max(x["rel"] for x in q), kanal=max(x["kanal_max"] for x in q), logiti=mere(z[:, -zl.shape[1]:], zl)["rel"],
             konacno=all(x.isfinite().all().item() for x in h + [z]))
    nll = torch.cat([nll_po_tokenu(m(input_ids=x[None], use_cache=False).logits, x[None]).cpu() for x in w[:N_P]])
    r["ppl"] = perplexity([nll]) / perplexity([NLL[:N_P]]) - 1
    n = zl.shape[1]                                                         # poslednjih n mesta golden prozora, token po token
    o, zz = m(input_ids=g[:, :-n], use_cache=True, logits_to_keep=1), []
    for t in range(g.shape[1] - n, g.shape[1]):
        o = m(input_ids=g[:, t:t + 1], cache=o.cache, use_cache=True); zz.append(o.logits)
    r["logiti_dec"] = mere(torch.cat(zz, 1), zl)["rel"]
    P, K, nn = 64, 72 if PROBA else 192, []
    o = m(input_ids=w[:2, :P], use_cache=True, logits_to_keep=1)
    for t in range(P, K):
        nn.append(-torch.log_softmax(o.logits[:, -1].double(), -1).gather(-1, w[:2, t:t + 1]).cpu())
        o = m(input_ids=w[:2, t:t + 1], cache=o.cache, use_cache=True)
    r["ppl_dec"] = perplexity([torch.cat(nn, 1)]) / perplexity([NLL[:2, P - 1:K - 1]]) - 1
    r["pada"] = [k for k in ("sloj", "kanal", "logiti", "logiti_dec") if not r[k] < TOL[d]] + [k for k in ("ppl", "ppl_dec") if not abs(r[k]) < TOL_PPL[d]] + ([] if r["konacno"] else ["konacno"])
    return r


rez = {}
for d in ("fp32", "fp16"):
    m = ucitaj_model(d, PROBA, DEV)
    print(f"\n{d}: tolerancija {TOL[d]:.0e}, perplexity {TOL_PPL[d]:.0e}\n{'':16s}{'sloj':>9s}{'kanal':>9s}{'logiti':>9s}{'logiti dec':>12s}{'ppl':>10s}{'ppl dec':>10s}  ishod")
    for ime, f in {**norma.VERZIJE, **MUTANTI}.items():
        if (ime, d) == ("akum_fp16", "fp32"): continue
        with privremeno(f): r = proveri(m, d)
        rez[f"{d} {ime}"] = r
        print(f"{ime:16s}{r['sloj']:9.1e}{r['kanal']:9.1e}{r['logiti']:9.1e}{r['logiti_dec']:12.1e}{r['ppl']:+10.1e}{r['ppl_dec']:+10.1e}  {'PROLAZ' if not r['pada'] else 'PAD: ' + ', '.join(r['pada'])}")
        if ime == "fused": print("   --- mutanti ---")
    del m
json.dump(rez, open("o3_model_proba.json" if PROBA else "o3_model.json", "w"), indent=1)
dobro = all(not rez[f"{d} {v}"]["pada"] for d in TOL for v in norma.VERZIJE)
print("\nKVALITET:", "original i fused PROLAZE; brzina sme da se meri" if dobro else "PAD: brzina se ne meri")
