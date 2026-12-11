"""⚠️ T4, Oblast 6: tile sweep Triton matmul-a (FP32, FMA put) prema cuBLAS FP32 (isto FMA). Bez GPU-a se preskače.

Dizajn merenja (sve iz Nedelja 2–3):
  - prostor konfiguracija filtriran modelom (sweep_space.py: spill, occupancy, AI) PRE merenja
  - ispravnost pre brzine: svaka konfiguracija prolazi error budget (numerika.matmul_bound) na tom obliku
  - prvi poziv (JIT) se meri odvojeno i NE ulazi u steady state
  - svaka konfiguracija se meri NAIZMENIČNO sa istim sidrom (cuBLAS): odnos je otporan na drift takta
  - takt se uzorkuje tokom merenja i dodeljuje VARIJANTI (split_by_variant), % vrha na taktu te varijante
  - pre sweep-a: zagrevanje dok se cuBLAS vreme ne smiri (settle_index), da prve konfiguracije ne plate hladan GPU
Upotreba:  python tile_sweep.py            (oba oblika)
           python tile_sweep.py 2048       (jedan oblik, N=M=K)
"""
import json
import sys
import time

import torch

if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
    sys.exit(0)

from tiled_triton import matmul
from bench import (abba, cuda_timer, time_events, settle_index, summarize, split_by_variant, state_summary,
                   NvsmiSampler, matmul_flops, peak_fp32_tflops)
from numerika import matmul_bound, U32
from quant import quantization

space = json.load(open("sweep_space_fp32.json"))
shapes = [(2048, 2048, 2048), (1120, 1120, 2048)]
if len(sys.argv) > 1:
    n = int(sys.argv[1])
    shapes = [(n, n, n)]

print(f"{len(space)} konfiguracija iz sweep_space_fp32.json | {torch.cuda.get_device_name()}")
results = []
for (M, N, K) in shapes:
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda")
    b = torch.randn(K, N, device="cuda")
    ref = a.double() @ b.double()
    lim = matmul_bound(a.double().abs() @ b.double().abs(), ref.abs(), K, U32)
    fl = matmul_flops(M, N, K)
    cub = lambda: torch.matmul(a, b)

    # zagrevanje GPU-a do smirenja (mereno na sidru)
    warm = time_events(cub, n_rep=200, n_warmup=0, inner=1)
    i = settle_index(warm, window=10, band=0.05)
    print(f"\n=== M={M} N={N} K={K} | zagrevanje: cuBLAS smiren posle {i} poziva "
          f"(prvi {warm[0]:.2f} ms, steady {summarize(warm[-50:])['median']:.2f} ms)")

    for cfg in space:
        BM, BN, BK, W = cfg["BM"], cfg["BN"], cfg["BK"], cfg["warps"]
        tri = lambda: matmul(a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=W, num_stages=1)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        c = tri(); torch.cuda.synchronize()
        first_ms = (time.perf_counter() - t0) * 1e3
        ok = bool(((c.double() - ref).abs() <= lim).all())
        if not ok:
            print(f"{BM}x{BN}x{BK} w{W}: NE PROLAZI error budget -> ne meri se")
            continue
        time_events(tri, n_rep=3, n_warmup=5)
        with NvsmiSampler(period_s=0.02) as smp:
            r = abba(cuda_timer(cub, n_rep=10, inner=3), cuda_timer(tri, n_rep=10, inner=3), rounds=2)   # duži slotovi: više uzoraka takta po slotu
        by = split_by_variant(smp.samples, r["slots"])
        stB, stA = state_summary(by.get("B", [])), state_summary(by.get("A", []))
        tf = fl / (r["B"]["median"] * 1e-3) / 1e12
        mhz = stB["sm_mhz"][1] if stB else None
        eff_q = quantization(M, N, K, BM, BN, BK, cfg["cta_sm"])
        ctas = eff_q[4]
        q_sm = eff_q[0] * eff_q[1] * (ctas / 40) / -(-ctas // 40)           # model B iz Oblasti 4
        row = dict(M=M, N=N, K=K, BM=BM, BN=BN, BK=BK, warps=W, regs=cfg["regs"], cta_sm=cfg["cta_sm"],
                   ai=cfg["ai"], first_ms=first_ms, ms=r["B"]["median"], tf=tf,
                   ratio_vs_cublas=r["ratio_B_over_A"]["median"], ratio_p10=r["ratio_B_over_A"]["p10"],
                   ratio_p90=r["ratio_B_over_A"]["p90"], mhz=mhz, mhz_cublas=stA["sm_mhz"][1] if stA else None,
                   pct_peak=tf / peak_fp32_tflops(mhz) if mhz else None, model_q=q_sm)
        results.append(row)
        pk = f"{row['pct_peak']:.0%}" if mhz else "-"
        fmt = lambda v: f"{v:.0f}" if v else "-"                          # nema uzorka u slotu -> "-", ne 0
        print(f"{BM:>3}x{BN:<3}x{BK:<2} w{W}: {tf:5.2f} TF | Triton/cuBLAS {row['ratio_vs_cublas']:.2f} "
              f"(p10 {row['ratio_p10']:.2f} / p90 {row['ratio_p90']:.2f}) | takt {fmt(mhz)} (cuBLAS "
              f"{fmt(row['mhz_cublas'])}) MHz | {pk} vrha | JIT {first_ms:.0f} ms | model q {q_sm:.0%}")

    best = sorted([x for x in results if x["N"] == N], key=lambda x: x["ratio_vs_cublas"])[:5]
    print(f"\nnajboljih 5 za M=N={N} (odnos Triton/cuBLAS, manje = bolje):")
    for x in best:
        print(f"   {x['BM']}x{x['BN']}x{x['BK']} w{x['warps']}: {x['ratio_vs_cublas']:.2f} "
              f"({x['tf']:.2f} TF, {x['cta_sm']} CTA/SM, AI {x['ai']:.1f}, model q {x['model_q']:.0%})")

json.dump(results, open("tile_sweep_results.json", "w"), indent=1)
print("\nsačuvano: tile_sweep_results.json")
