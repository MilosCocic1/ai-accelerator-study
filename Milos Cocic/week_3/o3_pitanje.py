import numpy as np, math
M = N = K = 1000; BM, BN, BK = 128, 64, 32
gm, gn, gk = math.ceil(M/BM), math.ceil(N/BN), math.ceil(K/BK)
print(f"(a) grid = {gm}·{gn} = {gm*gn} programa; K-petlja {gk} iteracija (poslednja: {K-(gk-1)*BK} od {BK} validnih)")
print(f"    poslednji tile po M: redovi {(gm-1)*BM}..{gm*BM-1}, validno {M-(gm-1)*BM}, maskirano {gm*BM-M}")
print(f"    poslednji tile po N: validno {N-(gn-1)*BN}, maskirano {gn*BN-N}")
pad = gm*BM * gn*BN * gk*BK
print(f"    tl.dot radi {gm*BM}×{gn*BN}×{gk*BK}; korisno {M*N*K/pad:.1%}, nule iz maske {1-M*N*K/pad:.1%}")

# (b) padding na K-repu: koja vrednost ne menja rezultat?
rng = np.random.default_rng(0)
A = -1 - rng.random((3, 5)); B = -1 - rng.random((5, 4))      # SVE vrednosti negativne
def pad(X, axis, v):                                            # dopuni K do 8, kao maska u poslednjem tile-u
    w = [(0, 0), (0, 0)]; w[axis] = (0, 3); return np.pad(X, w, constant_values=v)
maxplus = lambda A, B: (A[:, :, None] + B[None, :, :]).max(axis=1)
ref_mm, ref_mp = A @ B, maxplus(A, B)
print("\n(b) matmul,  other=0   :", np.allclose(pad(A, 1, 0) @ pad(B, 0, 0), ref_mm))
print("    max-plus, other=0   :", np.allclose(maxplus(pad(A, 1, 0), pad(B, 0, 0)), ref_mp),
      "-> rezultat", maxplus(pad(A, 1, 0), pad(B, 0, 0))[0, :2], "umesto", ref_mp[0, :2].round(3))
print("    max-plus, other=-inf:", np.allclose(maxplus(pad(A, 1, -np.inf), pad(B, 0, -np.inf)), ref_mp))
with np.errstate(invalid="ignore"):
    print("    matmul, smeće (NaN) u A-pad-u, B-pad = 0:", (pad(A, 1, np.nan) @ pad(B, 0, 0))[0, 0], " <- NaN·0 = NaN")
