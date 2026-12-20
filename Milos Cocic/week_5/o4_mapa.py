"""Oblast 4: mapa celog modela u eager rezimu: operator -> kernel -> broj poziva. Model se ne menja.

  python o4_mapa.py            T4: trace_map.py nad celim modelom (batch 1, S=256, FP32) -> o4_mapa.json
  python o4_mapa.py --proba    CPU: samo lista aten operatora i mesta gde host ceka
"""
import collections, json, sys, traceback
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from referenca import REPO, REV, ucitaj

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za listu operatora: --proba)")
POGLED = {"view", "t", "_unsafe_view", "transpose", "slice", "select", "unsqueeze", "expand", "reshape", "alias", "detach"}


class Operatori(TorchDispatchMode):
    """Broji operatore i pamti liniju koda biblioteke koja je napravila .item() (= cekanje na GPU)."""
    def __init__(self):
        super().__init__()
        self.c, self.item = collections.Counter(), collections.Counter()

    def __torch_dispatch__(self, f, t, a=(), k=None):
        n = f._overloadpacket.__name__
        if n not in POGLED:
            self.c[n] += 1
        if n == "_local_scalar_dense":
            okvir = [x for x in traceback.extract_stack() if "/transformers/" in x.filename]
            x = okvir[-1] if okvir else traceback.extract_stack()[-2]
            self.item[f"{x.filename.split('site-packages/')[-1].split('dist-packages/')[-1]}:{x.lineno}  {x.line}"] += 1
        return f(*a, **(k or {}))


@torch.no_grad()
def main():
    if PROBA:
        m = ucitaj(True)[0]
        ids = torch.randint(0, 49152, (1, 256))
    else:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32).eval().cuda()
        ids = torch.load("referenca/ulazi.pt", weights_only=True)["golden"].cuda()
    f = lambda: m(input_ids=ids, use_cache=False).logits
    f()
    with Operatori() as o:
        f()
    print(f"aten operatora koji nisu samo view: {sum(o.c.values())}  {dict(o.c.most_common())}")
    print("mesta gde host ceka vrednost (.item()):", dict(o.item) or "nema")
    if PROBA:
        return
    import trace_map
    rows, s, _ = trace_map.profile_callable(f, warmup=5, steps=1, trace_path="o4_trace.json")
    t, n = collections.defaultdict(float), collections.Counter()
    for r in rows:
        kljuc = (r.top_op or "-", r.device_op.split("<")[0].split("(")[0].replace("void ", "")[:60], r.kind)
        t[kljuc] += r.dur_us; n[kljuc] += 1
    print(f"\nkernela {s.n_kernels}, launch-eva {s.n_launches}, kopija D->H {s.n_dtoh}, H->D {s.n_htod}, sync {s.syncs_by_name}")
    print(f"zbir kernela {s.kernel_sum_us / 1e3:.2f} ms (pod profilerom, nije benchmark), GPU zauzet {s.gpu_busy_frac:.0%}")
    print(f"{'operator':46s}{'kernel':62s}{'poziva':>7s}{'ukupno us':>11s}{'po pozivu':>10s}")
    for k in sorted(t, key=t.get, reverse=True):
        print(f"{k[0][:45]:46s}{k[1]:62s}{n[k]:7d}{t[k]:11.0f}{t[k] / n[k]:10.1f}")
    json.dump([dict(op=k[0], kernel=k[1], vrsta=k[2], n=n[k], us=t[k]) for k in t], open("o4_mapa.json", "w"), indent=1)


main()
