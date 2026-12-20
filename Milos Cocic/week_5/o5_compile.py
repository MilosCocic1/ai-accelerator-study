"""Oblast 5: torch.compile na celom modelu: grafovi, graph break-ovi, guard-ovi, recompile-ovi, ispravnost.

  python o5_compile.py            T4, prave tezine
  python o5_compile.py --proba    CPU, nasumicne tezine (3 sloja)
"""
import collections, json, sys, time
import torch
import torch._dynamo as dynamo
from torch._dynamo.utils import counters
from metrike_t import mere
from referenca import REPO, REV, ucitaj

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV = "cpu" if PROBA else "cuda"
cekaj = (lambda: None) if PROBA else torch.cuda.synchronize


def grafova():
    return counters["stats"].get("unique_graphs", 0)


def poziv(f, ids):
    """(ms, broj novih grafova, izlaz); ceka kraj GPU-a."""
    g, t = grafova(), time.perf_counter()
    z = f(ids)
    cekaj()
    return (time.perf_counter() - t) * 1e3, grafova() - g, z


@torch.no_grad()
def main():
    folder = "referenca_proba" if PROBA else "referenca"
    if PROBA:
        m = ucitaj(True)[0]
    else:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32).eval().cuda()
    u = torch.load(f"{folder}/ulazi.pt", weights_only=True)
    zl = torch.load(f"{folder}/golden.pt", weights_only=True)["logiti"]
    ids, dug = u["golden"].to(DEV), u["prozori"][:1].to(DEV)
    eager = lambda x: m(input_ids=x, use_cache=False).logits

    e = dynamo.explain(eager)(ids)
    print(f"1) explain: grafova {e.graph_count}, graph break-ova {e.graph_break_count}, operatora u grafu {e.op_count}")
    for r in e.break_reasons:
        print("   break:", r.reason, "|", r.user_stack[-1] if r.user_stack else "")

    rez = dict(explain=dict(grafova=e.graph_count, breakova=e.graph_break_count))
    dynamo.reset(); counters.clear()
    for ime, kw in (("podrazumevano", {}), ("dynamic=True", dict(dynamic=True))):
        dynamo.reset(); counters.clear()
        f = torch.compile(eager, **kw)
        print(f"\n2) {ime}: oblik ulaza -> vreme poziva, novi grafovi")
        red = []
        for B, S in ((1, 256), (1, 256), (1, 128), (1, 64), (1, 512), (2, 256), (4, 256), (1, 256)):
            # clone(): guard proverava i da li je ulaz view, pa bi view sam izazvao dodatni recompile
            x = dug[:, :S].expand(B, S).clone() if S != 256 else ids.expand(B, S).clone()
            t, n, z = poziv(f, x)
            ez = eager(x)
            r = mere(z.flatten(0, 1), ez.flatten(0, 1))["rel"]
            red.append(dict(B=B, S=S, ms=t, novih=n, rel=r))
            print(f"   batch {B} S {S:3d}: {t:9.1f} ms  novih grafova {n}  razlika prema eager {r:.1e}")
        _, n, z = poziv(f, ids)                                             # isti sadrzaj i oblik kao prvi poziv
        print(f"   golden ulaz (batch 1 S 256): novih grafova {n}")
        g = mere(z[0, -zl.shape[1]:], zl[0])["rel"]
        print(f"   logiti prema golden-u: {g:.1e}; ukupno grafova {grafova()}; break-ovi {dict(counters['graph_break']) or 'nema'}")
        rez[ime] = dict(pozivi=red, golden=g, grafova=grafova())

    dynamo.reset(); counters.clear()
    try:
        torch.compile(eager, fullgraph=True)(ids)
        print("\n3) fullgraph=True: prolazi, ceo model je jedan graf")
        rez["fullgraph"] = True
    except Exception as ex:
        print(f"\n3) fullgraph=True: pada: {type(ex).__name__}: {str(ex)[:300]}")
        rez["fullgraph"] = False

    if not PROBA:
        import trace_map
        dynamo.reset()
        f = torch.compile(eager)
        for ime, fn in (("eager", lambda: eager(ids)), ("compile", lambda: f(ids))):
            for _ in range(5):
                fn()
            rows, s, _ = trace_map.profile_callable(fn, warmup=3, steps=1, trace_path=f"o5_{ime}.json")
            c = collections.Counter(("triton/" if "triton" in r.device_op.lower() else "") + r.device_op.split("<")[0].split("(")[0].replace("void ", "")[:70]
                                    for r in rows if r.kind == "kernel")
            rez["kernela_" + ime] = s.n_kernels
            print(f"\n4) {ime}: kernela {s.n_kernels}, sync {s.syncs_by_name}, zbir kernela {s.kernel_sum_us / 1e3:.2f} ms")
            for k, n in c.most_common(14):
                print(f"   {n:5d}  {k}")
        json.dump(rez, open("o5_rezultati.json", "w"), indent=1)


main()
