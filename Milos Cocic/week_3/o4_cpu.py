from quant import ctas_per_sm, quantization
# registri i shared iz ptxas -v za sm_75 (o3_ptx.py), FP32, 4 warpa
cfgs = {"64x64x32":  dict(BM=64,  BN=64, BK=32, regs=168, warps=4, smem=16384),
        "128x64x32": dict(BM=128, BN=64, BK=32, regs=255, warps=4, smem=24576)}
for name, c in cfgs.items():
    n, lim = ctas_per_sm(c["regs"], c["warps"], c["smem"])
    c["cta_sm"] = n
    print(f"{name}: {c['regs']} reg/nit, {c['smem']//1024} KiB smem -> ograničenja {lim} -> {n} CTA/SM, talas = {40*n} CTA")

print(f"\n{'N':>5} | {'64x64: CTA  talasa  tile  wave  UKUPNO':>40} | {'128x64: CTA  talasa  tile  wave  UKUPNO':>41}")
for N in list(range(960, 1153, 32)) + [1000, 1025, 1056]:
    row = f"{N:>5} |"
    for c in cfgs.values():
        t, k, w, tot, ctas, waves = quantization(N, N, 2048, c["BM"], c["BN"], c["BK"], c["cta_sm"])
        row += f" {ctas:>11} {waves:>7.2f} {t:>5.0%} {w:>5.0%} {tot:>7.0%}  |"
    print(row)
