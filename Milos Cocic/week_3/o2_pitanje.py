import math
BM, BN, BK, s, stages, thr, regs = 256, 128, 32, 2, 2, 256, 168
smem_stage = (BM*BK + BK*BN)*s
smem = smem_stage*stages
print(f"(a) smem: A {BM*BK*s} B + B {BK*BN*s} B = {smem_stage} B/stage x {stages} = {smem} B = {smem/1024:.0f} KiB")
lim = {"shared mem": 65536//smem, "registri": 65536//(thr*regs), "warpovi": 32//(thr//32), "max CTA": 16}
n = min(lim.values()); print("   ograničenja (CTA/SM):", lim, "->", n, "CTA,", n*thr//32, "warpova,", f"{n*thr/32/32:.0%}")
print("   akumulatori po niti:", BM*BN//thr, "FP32 registara od", regs)

print("\n(b) jedan stage po SM-u (40 SM, bez L2 reuse-a, 240 GB/s):")
flop = 2*BM*BN*BK; bw_sm = 240e9/40
t_mem = smem_stage/bw_sm
for tf in (27e12, 15e12):
    t_c = flop/(tf/40)
    print(f"   {tf/1e12:.0f} TF: računanje {t_c*1e6:.1f} us  vs  dovoz sledećeg stage-a {t_mem*1e6:.1f} us"
          f"  -> {'računanje skriva dovoz' if t_c > t_mem else 'dovoz duži: memory-bound'}")
print(f"   AI tile-a = {2*BM*BN/((BM+BN)*s):.1f} FLOP/B (koleno: 112,5 @27 TF, 62,5 @15 TF)")
lat = 600e-9   # PRETPOSTAVKA: DRAM latencija ~600 ns
print(f"   Little: u letu treba ~{lat*bw_sm/1024:.1f} KiB po SM-u; jedan prefetch stage = {smem_stage/1024:.0f} KiB")

print("\nwave quantization (1 CTA/SM -> talas = 40 CTA):")
for n_ in (1024, 2048, 4096):
    t = math.ceil(n_/BM)*math.ceil(n_/BN); w = t/40
    print(f"   n={n_}: {t} tile-ova = {w:.2f} talasa -> iskorišćenje {t/(math.ceil(w)*40):.0%}")
