import numpy as np

def matmul_tiled(A, B, BM, BN, BK):
    """Blokovani matmul + brojač elemenata prenetih iz 'spore' memorije (DRAM) u 'brzu' (SRAM/registri)."""
    M, K = A.shape; K2, N = B.shape; assert K == K2
    C = np.zeros((M, N), np.float32)
    loads = {"A": 0, "B": 0, "C_store": 0}
    for i0 in range(0, M, BM):                  # za svaki izlazni tile C[i0:i0+BM, j0:j0+BN]
        for j0 in range(0, N, BN):
            acc = np.zeros((min(BM, M-i0), min(BN, N-j0)), np.float32)   # akumulator: ostaje "na stolu"
            for k0 in range(0, K, BK):          # mainloop po K
                a = A[i0:i0+BM, k0:k0+BK]       # donesi tile A sa "magacina"
                b = B[k0:k0+BK, j0:j0+BN]       # donesi tile B
                loads["A"] += a.size; loads["B"] += b.size
                acc += a @ b                    # sav račun nad podacima koji su već "na stolu"
            C[i0:i0+BM, j0:j0+BN] = acc
            loads["C_store"] += acc.size
    return C, loads

rng = np.random.default_rng(0)
M, N, K = 256, 192, 128
A = rng.standard_normal((M, K)).astype(np.float32)
B = rng.standard_normal((K, N)).astype(np.float32)
ref = A.astype(np.float64) @ B.astype(np.float64)

print(f"M={M} N={N} K={K}, FLOP = 2MNK = {2*M*N*K:,}")
print(f"minimum (svaki element A i B tačno jednom): {M*K + K*N:,} elemenata\n")
print(f"{'BM×BN×BK':>12} {'A učitano':>10} {'B učitano':>10} {'A puta':>7} {'B puta':>7} {'FLOP/elem':>9} {'AI FP32':>8} {'max|err|':>9}")
for BM, BN, BK in [(1,1,K), (8,8,32), (32,32,32), (64,64,32), (128,64,32), (64,128,32), (256,192,128)]:
    C, L = matmul_tiled(A, B, BM, BN, BK)
    err = np.abs(C - ref).max()
    ld = L["A"] + L["B"]
    ai = 2*M*N*K / (ld*4)                       # FLOP po bajtu ulaza (FP32), bez upisa C
    print(f"{f'{BM}×{BN}×{BK}':>12} {L['A']:>10,} {L['B']:>10,} {L['A']//(M*K):>7} {L['B']//(K*N):>7} "
          f"{2*M*N*K/ld:>9.1f} {ai:>8.2f} {err:>9.1e}")

# formula: A se čita N/BN puta, B M/BM puta -> AI tile-a = 2·BM·BN / ((BM+BN)·s), ne zavisi od K ni BK
print("\nformula 2·BM·BN/((BM+BN)·4):", {f"{bm}×{bn}": round(2*bm*bn/((bm+bn)*4), 2) for bm, bn in [(1,1),(8,8),(32,32),(64,64)]})

# BK menja samo veličinu "stola", ne broj prenosa
for BK in (8, 32, 128):
    _, L = matmul_tiled(A, B, 64, 64, BK)
    print(f"BM=BN=64, BK={BK:>3}: A+B učitano {L['A']+L['B']:,}, stol (A tile + B tile + acc) = {(64*BK*2 + 64*64)*4/1024:.0f} KiB")
