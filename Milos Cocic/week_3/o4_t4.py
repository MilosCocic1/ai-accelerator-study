"""⚠️ T4, Oblast 4: (1) test_tiled.py na pravom GPU-u, (2) sweep N: izmereni TF naspram modela tile+wave quantization.
Bez GPU-a se preskače."""
import subprocess
import sys
import torch

if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    print(subprocess.run([sys.executable, "-m", "pytest", "-q", "test_tiled.py"], capture_output=True, text=True).stdout[-400:])

    import statistics
    from tiled_triton import matmul
    from bench import abba, cuda_timer, state_line, NvsmiSampler, matmul_flops
    from quant import ctas_per_sm, quantization
    from o3_ptx import ptxas_info

    tiles = {"64x64": (64, 64, 32), "128x64": (128, 64, 32)}
    occ = {}
    for name, (BM, BN, BK) in tiles.items():                  # occupancy iz TVOJE verzije Triton-a
        info = ptxas_info(75, "fp32", BM, BN, BK, 4, 2)
        occ[name], lim = ctas_per_sm(info["regs"], 4, info["shared"])
        print(f"{name}: {info} -> {occ[name]} CTA/SM {lim}, talas = {40 * occ[name]} CTA")

    K = 2048
    a_full = torch.randn(1600, K, device="cuda")
    b_full = torch.randn(K, 1600, device="cuda")
    rows = []
    with NvsmiSampler() as smp:
        for N in range(512, 1601, 32):
            a, b = a_full[:N].contiguous(), b_full[:, :N].contiguous()
            fA = lambda: matmul(a, b, *tiles["64x64"])
            fB = lambda: matmul(a, b, *tiles["128x64"])
            fA(); fB(); torch.cuda.synchronize()
            r = abba(cuda_timer(fA, n_rep=5, inner=3), cuda_timer(fB, n_rep=5, inner=3), rounds=1)
            fl = matmul_flops(N, N, K)
            tf = {"64x64": fl / (r["A"]["median"] * 1e-3) / 1e12, "128x64": fl / (r["B"]["median"] * 1e-3) / 1e12}
            mod = {k: quantization(N, N, K, *t, occ[k])[3] for k, t in tiles.items()}
            rows.append((N, tf, mod))
    print(state_line(smp.summary()))

    # normalizacija: TF / (median TF na oblicima gde model kaže ≥ 95%) -> "relativna efikasnost"
    ref = {k: statistics.median([r[1][k] for r in rows if r[2][k] >= 0.95] or [max(r[1][k] for r in rows)]) for k in tiles}
    print(f"\n{'N':>5} | {'64x64: TF  izmereno/ref  model':>32} | {'128x64: TF  izmereno/ref  model':>33} | bolji")
    for N, tf, mod in rows:
        best = max(tf, key=tf.get)
        print(f"{N:>5} | {tf['64x64']:>9.2f} {tf['64x64']/ref['64x64']:>13.0%} {mod['64x64']:>6.0%}  | "
              f"{tf['128x64']:>10.2f} {tf['128x64']/ref['128x64']:>13.0%} {mod['128x64']:>6.0%}  | {best}")
