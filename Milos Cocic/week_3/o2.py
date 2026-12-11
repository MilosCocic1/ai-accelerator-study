import numpy as np

def matmul_hier(A, B, BM, BN, BK, TM, TN):
    """3 nivoa: CTA tile (shared mem) -> tile niti (registri) -> FMA.
    Broji: global->smem elemente, smem->registar elemente, FMA-ove."""
    M, K = A.shape; _, N = B.shape
    C = np.zeros((M, N), np.float32)
    cnt = dict(gmem=0, smem=0, fma=0)
    for i0 in range(0, M, BM):
        for j0 in range(0, N, BN):                        # jedan CTA (thread-blok)
            acc = np.zeros((BM, BN), np.float32)          # akumulatori, raspoređeni po nitima (registri)
            for k0 in range(0, K, BK):
                As = A[i0:i0+BM, k0:k0+BK]; Bs = B[k0:k0+BK, j0:j0+BN]   # DRAM/L2 -> shared mem
                cnt["gmem"] += As.size + Bs.size
                for ti in range(0, BM, TM):               # svaka nit: tile TM x TN
                    for tj in range(0, BN, TN):
                        for k in range(BK):               # korak k: nit uzme TM iz As i TN iz Bs
                            a = As[ti:ti+TM, k]; b = Bs[k, tj:tj+TN]
                            cnt["smem"] += TM + TN
                            acc[ti:ti+TM, tj:tj+TN] += np.outer(a, b)   # TM*TN FMA iz registara
                            cnt["fma"] += TM * TN
            C[i0:i0+BM, j0:j0+BN] = acc
    return C, cnt

rng = np.random.default_rng(0)
M = N = K = 64
A = rng.standard_normal((M, K)).astype(np.float32); B = rng.standard_normal((K, N)).astype(np.float32)
ref = A.astype(np.float64) @ B
print(f"{'CTA BMxBN':>10} {'nit TMxTN':>10} {'FMA/gmem el.':>13} {'FMA/smem el.':>13} {'max|err|':>9}")
for BM, BN, TM, TN in [(16,16,1,1), (32,32,1,1), (32,32,4,4), (64,32,8,4), (64,64,8,8)]:
    C, c = matmul_hier(A, B, BM, BN, 8, TM, TN)
    print(f"{f'{BM}x{BN}':>10} {f'{TM}x{TN}':>10} {c['fma']/c['gmem']:>13.1f} {c['fma']/c['smem']:>13.2f} "
          f"{np.abs(C-ref).max():>9.1e}")
print("formula na oba nivoa: reuse = X*Y/(X+Y)  ->  32x32: 16, 4x4: 2, 8x4: 2.67, 8x8: 4")

# --- T4 (CC 7.5) budžet po SM-u ---
T4 = dict(smem=64*1024, regs=65536, warps=32, ctas=16)
def occupancy(threads, regs_per_thread, smem_bytes):
    lim = {"niti/warpovi": T4["warps"] // (threads // 32),
           "registri": T4["regs"] // (threads * regs_per_thread),
           "shared mem": T4["smem"] // smem_bytes if smem_bytes else 99,
           "max CTA": T4["ctas"]}
    n = min(lim.values()); who = [k for k, v in lim.items() if v == n]
    return n, n * threads // 32, who

print("\nT4 occupancy (registri po niti su PRETPOSTAVKA, prave daje kompajler):")
print(f"{'konfiguracija':44} {'CTA/SM':>6} {'warp/SM':>8} {'occ.':>5}  ograničava")
for name, thr, regs, smem in [
    ("FP32 128x64, BK=8, 256 niti, 8x4/nit, ~64 reg",   256, 64,  (128*8 + 8*64)*4*2),
    ("FP32 64x64,  BK=8, 256 niti, 4x4/nit, ~40 reg",   256, 40,  (64*8 + 8*64)*4*2),
    ("FP32 128x128,BK=8, 256 niti, 8x8/nit, ~128 reg",  256, 128, (128*8 + 8*128)*4*2)]:
    n, w, who = occupancy(thr, regs, smem)
    print(f"{name:44} {n:>6} {w:>8} {w/32:>5.0%}  {', '.join(who)}   (smem {smem/1024:.0f} KiB/CTA)")
