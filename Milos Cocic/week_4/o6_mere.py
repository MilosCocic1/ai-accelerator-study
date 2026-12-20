"""⚠️ T4, zavrsni blok merenja Nedelje 4: softmax (fused/online/torch) i normalizacija. ABBA po parovima, CUDA Graph,
takt i snaga po varijanti. "Ekv. prolaza" = vreme × izmereni DRAM protok / velicina matrice."""
import statistics
import torch
from bench import abba, time_events, split_by_variant, state_summary, NvsmiSampler
DRAM = 238e9


def graph_of(fn, inner):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner): fn()
    return g.replay


def par(naslov, x, a, b, inner=20, rounds=6):
    (na, fa, pa), (nb, fb, pb) = a, b; B = x.numel() * x.element_size()
    d = (fa().float() - fb().float()).abs().max().item(); assert d < 2e-5, (naslov, d)      # ispravnost pre brzine
    ga, gb = graph_of(fa, inner), graph_of(fb, inner)
    mer = lambda g: (lambda: statistics.median(time_events(g, n_rep=5, n_warmup=1)) / inner)
    mer(ga)(); mer(gb)()
    with NvsmiSampler() as smp: r = abba(mer(ga), mer(gb), rounds=rounds)
    st = split_by_variant(smp.samples, r["slots"]); q = r["ratio_B_over_A"]
    print(f"\n{naslov}  [{tuple(x.shape)}, {B / 2**20:.0f} MiB]")
    for v, n, p in (("A", na, pa), ("B", nb, pb)):
        t = r[v]["median"]; s = state_summary(st.get(v, []))
        print(f"   {n:20s} {t:.4f} ms | ekv. prolaza {t * 1e-3 * DRAM / B:5.2f} (ocekivano {p if p else '?'}) | "
              + (f"{s['sm_mhz'][1]:.0f} MHz, {s['power_w'][1]:.0f} W" if s else "takt n/a"))
    print(f"   {na} / {nb} = {1 / q['median']:.2f}x  (po rundama {1 / q['max']:.2f}-{1 / q['min']:.2f})")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
    else:
        from norm_triton import layer_norm, layer_norm_naive, rms_norm
        from softmax_triton import softmax, softmax_online
        F = torch.nn.functional; print(torch.cuda.get_device_name(), "torch", torch.__version__)
        x = torch.randn(4096, 4096, device="cuda"); N = 4096
        fused, onl, tor = ("fused", lambda: softmax(x), 2), ("online", lambda: softmax_online(x, block=1024), 3), ("torch.softmax", lambda: torch.softmax(x, -1), None)
        par("1) softmax: online naspram fused", x, onl, fused)
        par("2) softmax: torch naspram fused", x, tor, fused)
        w = torch.randn(64, 262144, device="cuda")
        par("3) sirok red: torch naspram online", w, ("torch.softmax", lambda: torch.softmax(w, -1), None), ("online", lambda: softmax_online(w), 3))
        ln = ("LN Triton", lambda: layer_norm(x), 2)
        par("4) LayerNorm: naivno naspram fused", x, ("LN naivno (7 kernela)", lambda: layer_norm_naive(x), None), ln)
        par("5) LayerNorm: torch naspram Triton", x, ("F.layer_norm", lambda: F.layer_norm(x, (N,)), None), ln)
        z = x - x.mean(-1, keepdim=True)
        print("\n6) LayerNorm naspram RMSNorm (razlicite funkcije; ulaz centriran da izlazi budu uporedivi)")
        par("   LN naspram RMS", z, ("LN Triton", lambda: layer_norm(z), 2), ("RMS Triton", lambda: rms_norm(z, eps=1e-5), 2))
