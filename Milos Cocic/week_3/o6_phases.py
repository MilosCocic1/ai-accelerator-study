"""⚠️ T4, Oblast 6 (zatvara otvoreno iz Nedelje 2): hladan start, prvi poziv, warmup i steady state,
FP32 / FP16 / BF16, eager naspram torch.compile, sa taktom po varijanti. Bez GPU-a se preskače.
Operacija: y = gelu(x @ W + b)  (matmul + bias + aktivacija: ono što compile može da spoji)."""
import time
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    from bench import (cold_start, time_events, phases, abba, cuda_timer, split_by_variant, state_summary,
                       NvsmiSampler, matmul_flops)

    # 1) hladan start: novi proces (import + CUDA kontekst + cuBLAS handle + prvi poziv)
    cs = cold_start("import torch; a = torch.randn(2048, 1024, device='cuda'); w = torch.randn(1024, 4096, device='cuda')",
                    "a @ w")
    print(f"hladan start (novi proces): setup {cs['setup_ms']:.0f} ms | prvi matmul {cs['first_call_ms']:.1f} ms | "
          f"drugi {cs['second_call_ms']:.2f} ms")

    M, K, N = 2048, 1024, 4096
    fl = matmul_flops(M, N, K)
    print(f"\n{'dtype':9s} {'način':8s} {'prvi poziv':>11} {'settle':>7} {'warmup':>9} {'steady median':>14} {'TF':>6}")
    steady_fns = {}
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(M, K, device="cuda", dtype=dt)
        w = torch.randn(K, N, device="cuda", dtype=dt) / K ** 0.5
        bias = torch.randn(N, device="cuda", dtype=dt)
        eager = lambda x=x, w=w, bias=bias: F.gelu(x @ w + bias)
        comp = torch.compile(lambda x, w, bias: F.gelu(x @ w + bias))
        compiled = lambda x=x, w=w, bias=bias: comp(x, w, bias)
        ref = F.gelu(x.float() @ w.float() + bias.float())
        for mode, f in (("eager", eager), ("compile", compiled)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            y = f(); torch.cuda.synchronize()
            first = (time.perf_counter() - t0) * 1e3
            err = ((y.float() - ref).abs().max() / ref.abs().max()).item()      # grubo: da li je uopšte ispravno
            t = time_events(f, n_rep=80, n_warmup=0, inner=1)
            ph = phases(t, first)
            st = ph["steady"]
            med = st["median"] if st else float("nan")
            print(f"{str(dt)[6:]:9s} {mode:8s} {first:>9.0f} ms {str(ph['settle_index']):>7} "
                  f"{(ph['warmup_ms'] or 0):>7.1f} ms {med:>11.3f} ms {fl / (med * 1e-3) / 1e12:>6.2f}   (rel. greška {err:.1e})")
            steady_fns[(dt, mode)] = f

    print("\neager (A) naspram compile (B), naizmenično, takt PO VARIJANTI:")
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        with NvsmiSampler(period_s=0.02) as smp:
            r = abba(cuda_timer(steady_fns[(dt, "eager")], inner=5), cuda_timer(steady_fns[(dt, "compile")], inner=5), rounds=6)
        by = split_by_variant(smp.samples, r["slots"])
        sa, sb = state_summary(by.get("A", [])), state_summary(by.get("B", []))
        mhz = lambda s: f"{s['sm_mhz'][1]:.0f} MHz / {s['power_w'][1]:.0f} W" if s else "-"
        print(f"  {str(dt)[6:]:9s} compile/eager = {r['ratio_B_over_A']['median']:.2f} "
              f"(p10 {r['ratio_B_over_A']['p10']:.2f} / p90 {r['ratio_B_over_A']['p90']:.2f}) | "
              f"eager {mhz(sa)} | compile {mhz(sb)}")
