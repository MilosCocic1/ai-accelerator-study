"""Oblast 2 (H5): koliko kernela se stvarno pokrene na T4? Broji se, vreme se NE meri.

  python o2_put.py            T4 -> o2_put.json
  python o2_put.py --proba    CPU: proverava KOD (umesto kernela broji operatore)
"""
import collections, json, re, sys, warnings
import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import norma
from host_alat import Snimi, ime
from metrike_t import mere
from o2_alat import kopija, ucitaj_model

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, N, EPS = "cpu" if PROBA else "cuda", 576, 1e-5


def kerneli(fn):
    """Lista imena kernela (na CPU-u: operatora) za jedan poziv."""
    if PROBA:
        with Snimi() as s: fn()
        return [ime(f) for f, *_ in s.niz]
    import trace_map
    rows, *_ = trace_map.profile_callable(fn, warmup=3, steps=1, trace_path="o2_trace_tmp.json", record_shapes=False)
    return [r.device_op for r in rows if r.kind == "kernel"]


def kratko(k):
    m = re.search(r"(\w*(?:[Kk]ernel|Functor)\w*)", k.replace("at::native::", "").replace("(anonymous namespace)::", ""))
    return m.group(1) if m else k[:40]


@torch.no_grad()
def main():
    rez, g = {}, torch.Generator().manual_seed(0)
    nas = lambda *s: torch.randn(*s, generator=g)
    w32 = (0.5 + torch.rand(N, generator=g)).to(DEV)
    print(f"1) sama norma, N = {N}   (tacnost: prema FP64)")
    print(f"   {'slucaj':34s}{'original':>9s}{'fused':>7s}{'rel fused':>11s}  kerneli fused")
    for d, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        n = LlamaRMSNorm(N, EPS).to(DEV, dt); n.weight.data = w32.to(dt)
        duz = nas(N * 1 + 1).to(DEV, dt)
        vel = nas(1, 8, N); vel[0, 0, 507] = 19453.
        ulazi = {"decode (1, 1, 576)": nas(1, 1, N).to(DEV, dt), "prefill (4, 256, 576)": nas(4, 256, N).to(DEV, dt),
                 "element 19 453": vel.to(DEV, dt), "adresa pomerena za 1 element": duz[1:].view(1, 1, N),
                 "nije contiguous (Pitanje 2)": nas(1, N, 8).to(DEV, dt).transpose(1, 2)}
        for s, x in ulazi.items():
            k = {}
            for v in norma.VERZIJE:
                with norma.verzija(v): k[v] = kerneli(lambda: n(x)); z = n(x)
            xd = x.double()
            e = mere(z, n.weight.double() * xd / (xd.pow(2).mean(-1, keepdim=True) + EPS).sqrt())["rel_token"]
            im = collections.Counter(map(kratko, k["fused"]))
            rez[f"{d} {s}"] = dict(original=len(k["original"]), fused=len(k["fused"]), rel=e, kerneli=k["fused"])
            print(f"   {d + ' ' + s:34s}{len(k['original']):9d}{len(k['fused']):7d}{e:11.1e}  {' + '.join(f'{c}x {a}' for a, c in im.items())}")
    with warnings.catch_warnings(record=True) as up:
        warnings.simplefilter("always")
        x = nas(1, 1, N).to(DEV, torch.float16)
        k = kerneli(lambda: F.rms_norm(x, (N,), w32, EPS))
    rez["fp16 ulaz, fp32 tezina"] = dict(fused=len(k), kerneli=k, upozorenje=any("Mismatch dtype" in str(u.message) for u in up))
    print(f"   {'fp16 ulaz, fp32 tezina':34s}{'-':>9s}{len(k):7d}{'':11s}  upozorenje: {rez['fp16 ulaz, fp32 tezina']['upozorenje']}")

    print("\n2) ceo decode korak, batch 1, eager")
    ocek = dict(fp32=(1157, 852), fp16=(1281, 854))
    for d in ("fp32", "fp16"):
        m = ucitaj_model(d, PROBA, DEV)
        ids = torch.arange(100, 357, device=DEV)[None]
        kes = m(input_ids=ids[:, :256], use_cache=True, logits_to_keep=1).cache
        korak = lambda: m(input_ids=ids[:, 256:], cache=kopija(kes), use_cache=True).logits
        for v, o in zip(norma.VERZIJE, ocek[d]):
            with norma.verzija(v): k = kerneli(korak)
            rez[f"model {d} {v}"] = len(k)
            print(f"   {d} {v:9s}{len(k):6d} " + ("operatora (proba, 3 sloja)" if PROBA else f"kernela, ocekivano {o}: {'DA' if len(k) == o else 'NE'}"))
        del m, kes
    json.dump(rez, open("o2_put_proba.json" if PROBA else "o2_put.json", "w"), indent=1)
    print("prekidac na kraju:", norma.trenutna())


main()
