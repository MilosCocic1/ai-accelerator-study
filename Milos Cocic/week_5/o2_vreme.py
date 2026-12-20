"""Oblast 2: koliko traje JEDAN sloj (batch 1, S=256, FP32), naspram samo njegovih matmul-ova.

Redosled: ispravnost -> koji operatori se izvrse -> prvi poziv -> ABBA merenje (takt i snaga po varijanti).
  python o2_vreme.py            T4, prave tezine
  python o2_vreme.py --proba    provera koda na CPU-u (vremena tu nista ne znace)
"""
import collections, statistics, sys, time
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
import bench
from referenca import REPO, REV, ucitaj

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, L, INNER = ("cpu", 1, 2) if PROBA else ("cuda", 5, 20)
S, D = 256, 576
GFLOP = (2 * S * (2 * D * D + 2 * D * 192 + 3 * D * 1536) + 4 * S * S * D) / 1e9
PREDVIDJANJE = dict(matmuli=GFLOP / 3.6, sloj=GFLOP / 3.6 + 0.20)          # ms, zapisano PRE merenja
POGLED = {"view", "t", "_unsafe_view", "transpose", "slice", "unsqueeze", "expand", "reshape", "alias", "detach"}


class Operatori(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.c = collections.Counter()

    def __torch_dispatch__(self, f, t, a=(), k=None):
        if f._overloadpacket.__name__ not in POGLED:
            self.c[f._overloadpacket.__name__] += 1
        return f(*a, **(k or {}))


def main():
    folder = "referenca_proba" if PROBA else "referenca"
    if PROBA:
        m = ucitaj(True)[0]
    else:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32).eval()
    h = torch.load(f"{folder}/golden.pt", weights_only=True)["slojevi"]
    x, cilj = h[L].to(DEV), h[L + 1].to(DEV)
    m = m.to(DEV)
    s = m.model.layers[L]
    poz = m.model.rotary_emb(x, torch.arange(S, device=DEV)[None])
    sloj = lambda: s(x, position_embeddings=poz)

    lin, ulazi = [mod for mod in s.modules() if isinstance(mod, torch.nn.Linear)], {}
    kuke = [mod.register_forward_pre_hook(lambda md, a: ulazi.__setitem__(md, a[0].clone())) for mod in lin]
    t = time.perf_counter()
    y = sloj()
    e = ((y.double() - cilj.double()).norm() / cilj.double().norm()).item()   # .item() ceka GPU
    prvi = (time.perf_counter() - t) * 1e3
    for k in kuke:
        k.remove()
    print(f"ispravnost: sloj {L}, ulaz iz golden-a, razlika prema golden izlazu {e:.1e}")
    if not e < 1e-5:
        raise SystemExit("izlaz se ne slaze sa golden-om: brzina se ne meri")
    with Operatori() as o:
        sloj()
    print(f"operatora koji racunaju: {sum(o.c.values())} {dict(o.c)}")

    q, k, v = (torch.randn(1, 9, S, 64, device=DEV) for _ in range(3))
    def matmuli():
        for mod in lin:
            mod(ulazi[mod])
        F.scaled_dot_product_attention(q, k, v, is_causal=True)

    if PROBA:
        def merac(fn):
            def f():
                t = time.perf_counter(); fn(); return (time.perf_counter() - t) * 1e3
            return f
        cekaj = lambda: None
    else:
        merac = lambda fn: bench.cuda_timer(fn, n_rep=10, inner=INNER)
        cekaj = torch.cuda.synchronize
    for _ in range(3 if PROBA else 200):                                    # warmup obe varijante
        sloj(); matmuli()
    cekaj()
    with bench.NvsmiSampler() as smp:
        r = bench.abba(merac(sloj), merac(matmuli), rounds=2 if PROBA else 30)
    po = bench.split_by_variant(smp.samples, r["slots"])

    host = []                                                              # samo SLANJE posla, bez cekanja na GPU
    for _ in range(2 if PROBA else 30):
        cekaj(); t = time.perf_counter()
        for _ in range(INNER):
            sloj()
        host.append((time.perf_counter() - t) / INNER * 1e3)
    cekaj()

    print(f"prvi poziv (sa proverom izlaza): {prvi:.1f} ms")
    for ime, kljuc in (("sloj", "A"), ("matmuli", "B")):
        z = r[kljuc]
        print(f"{ime:8s} median {z['median']:.3f} ms (p10 {z['p10']:.3f}, p90 {z['p90']:.3f}, n={z['n']}) | predvidjeno {PREDVIDJANJE[ime]:.2f} ms"
              f" | {GFLOP / z['median']:.2f} TFLOP/s\n         {bench.state_line(bench.state_summary(po.get(kljuc, [])))}")
    print(f"razlika sloj - matmuli: {(r['A']['median'] - r['B']['median']) * 1e3:.0f} us | matmuli/sloj {r['ratio_B_over_A']['median']:.2f}")
    print(f"host: slanje jednog sloja {statistics.median(host):.3f} ms")


if __name__ == "__main__":
    with torch.no_grad():
        main()
