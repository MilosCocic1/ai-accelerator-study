"""⚠️ T4, Oblast 3: naivni naspram fused softmax-a. ABBA, takt i snaga po varijanti, CUDA Graph (bez host overhead-a).
Velika matrica (64 MiB >> L2 = 4 MiB) i mala (0,5 MiB < L2): druga proverava hipotezu o "toplom" drugom čitanju."""
import statistics
import torch
from bench import bandwidth, abba, time_events, split_by_variant, state_summary, NvsmiSampler


def graph_of(fn, inner):
    """`inner` poziva snimljeno u jedan CUDA Graph; vraća funkciju koja ih pusti jednim launch-om."""
    for _ in range(3): fn()                       # JIT i alokacije pre snimanja
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner): fn()
    return g.replay


if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    from softmax_triton import softmax, softmax_naive
    for M, N, inner in ((4096, 4096, 20), (512, 256, 1000)):
        x = torch.randn(M, N, device="cuda"); B = M * N * 4
        d = (softmax(x) - torch.softmax(x, -1)).abs().max().item(); assert d < 1e-5, d      # ispravnost pre brzine
        gA, gB = graph_of(lambda: softmax_naive(x), inner), graph_of(lambda: softmax(x), inner)
        mer = lambda g: (lambda: statistics.median(time_events(g, n_rep=5, n_warmup=1)) / inner)
        mer(gA)(); mer(gB)()                                                                 # zagrevanje
        with NvsmiSampler() as smp:
            r = abba(mer(gA), mer(gB), rounds=6)
        st = split_by_variant(smp.samples, r["slots"])
        print(f"\n{M}×{N} FP32, matrica {B/2**20:.1f} MiB")
        for v, ime, prolaza in (("A", "naivna", 8), ("B", "fused", 2)):
            b = bandwidth(r["raw"][v], prolaza * B); s = state_summary(st.get(v, []))
            clk = f"takt {s['sm_mhz'][1]:.0f} MHz, {s['power_w'][1]:.0f} W" if s else "takt n/a"
            print(f"   {ime:7s} median {r[v]['median']:.4f} ms (p10 {r[v]['p10']:.4f} / p90 {r[v]['p90']:.4f}) | ideal {b['ideal_ms']:.4f} ms"
                  f" | {b['gbs']:.0f} GB/s = {b['frac']:.0%} izmerenog DRAM-a | {clk}")
        q = r["ratio_B_over_A"]
        print(f"   naivna/fused = {1/q['median']:.2f}x (opseg po rundama {1/q['max']:.2f}-{1/q['min']:.2f})")
