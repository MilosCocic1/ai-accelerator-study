"""Oblast 2, provera objasnjenja: da li sloj ceka na host?

CUDA Graph jednom snimi sve kernele i pusti ih jednim pozivom, pa Python vise ne ucestvuje -> cisto GPU vreme.
Batch 4 daje GPU-u 4x vise posla sa istim brojem kernela -> host vreme treba da ostane isto.
"""
import statistics, time
import torch
import torch.nn.functional as F
import bench
from referenca import REPO, REV

if not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno")
from transformers import AutoModelForCausalLM

L, S, N = 5, 256, 50


def snimi(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(N):
            fn()
    return lambda: statistics.median(bench.time_events(g.replay, n_rep=3, n_warmup=0)) / N


@torch.no_grad()
def main():
    m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32).eval().cuda()
    h = torch.load("referenca/golden.pt", weights_only=True)["slojevi"]
    s = m.model.layers[L]
    lin = [mod for mod in s.modules() if isinstance(mod, torch.nn.Linear)]
    for B in (1, 4):
        x = h[L].cuda().repeat(B, 1, 1)
        poz = m.model.rotary_emb(x, torch.arange(S, device="cuda")[None])
        ulazi = {}
        kuke = [mod.register_forward_pre_hook(lambda md, a: ulazi.__setitem__(md, a[0].clone())) for mod in lin]
        s(x, position_embeddings=poz)
        for k in kuke:
            k.remove()
        q, k, v = (torch.randn(B, 9, S, 64, device="cuda") for _ in range(3))

        def sloj():
            s(x, position_embeddings=poz)

        def matmuli():
            for mod in lin:
                mod(ulazi[mod])
            F.scaled_dot_product_attention(q, k, v, is_causal=True)

        ga, gb = snimi(sloj), snimi(matmuli)
        for _ in range(5):
            ga(); gb()
        with bench.NvsmiSampler() as smp:
            r = bench.abba(ga, gb, rounds=20)
        po = bench.split_by_variant(smp.samples, r["slots"])
        host, obicno = [], []
        for _ in range(30):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                sloj()
            host.append((time.perf_counter() - t) * 100)                   # ms po sloju
            torch.cuda.synchronize()
            obicno.append((time.perf_counter() - t) * 100)
        a, b = r["A"], r["B"]
        print(f"batch {B}: cisto GPU vreme  sloj {a['median']:.3f} ms (p10 {a['p10']:.3f}, p90 {a['p90']:.3f}) | matmuli {b['median']:.3f} ms"
              f" | ostatak {(a['median'] - b['median']) * 1e3:.0f} us")
        print(f"         obicno: slanje (host) {statistics.median(host):.3f} ms, do kraja GPU-a {statistics.median(obicno):.3f} ms po sloju")
        for ime, kljuc in (("sloj", "A"), ("matmuli", "B")):
            print(f"         {ime}: {bench.state_line(bench.state_summary(po.get(kljuc, [])))}")


main()
