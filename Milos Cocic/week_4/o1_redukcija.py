"""Nedelja 4, Oblast 1: redukcija od petlje do stabla (CPU; Triton kroz interpreter)."""
import os
os.environ.setdefault("TRITON_INTERPRET", "1")
import numpy as np, torch, triton, triton.language as tl

# 1) stablo: isti posao (N-1 sabiranja), log2(N) koraka umesto N-1
def tree_sum(x):
    x, koraci, rad = x.copy(), 0, 0
    while x.size > 1:
        if x.size % 2: x = np.append(x, x.dtype.type(0))    # neutralni element na neparnom kraju
        x = x[0::2] + x[1::2]; koraci += 1; rad += x.size
    return x[0], koraci, rad

print("1) stablo na 8 brojeva:", tree_sum(np.array([3, 1, 7, 0, 4, 1, 6, 3], np.float32)))
rng = np.random.default_rng(0)
print("\n   N        koraka petlja/stablo   greška/(Σ|x|) u u_fp32: petlja | stablo  (median 50 nizova, uniform>0)")
for N in (256, 4096, 65536):
    X = rng.random((50, N), dtype=np.float32); ref = X.astype(np.float64).sum(1)
    seq = np.cumsum(X, axis=1, dtype=np.float32)[:, -1]
    tr = [tree_sum(x) for x in X]
    e = lambda s: np.median(np.abs(np.asarray(s, np.float64) - ref) / ref) * 2**24
    print(f"   {N:6d}   {N-1:6d} / {tr[0][1]:2d}             {e(seq):8.2f} | {e([t[0] for t in tr]):.2f}")

# 2) dva nivoa u Tritonu: svaki CTA svede svoj blok na jedan broj, drugi kernel svede delimične zbirove
@triton.jit
def partial_sum(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + off, mask=off < N, other=0.0)       # 0 = neutralni element za Σ
    tl.store(out_ptr + pid, tl.sum(x, axis=0))

def reduce_sum(x, BLOCK):
    nivoi = [x.numel()]
    while x.numel() > 1:
        n = -(-x.numel() // BLOCK); out = torch.empty(n, dtype=x.dtype, device=x.device)
        partial_sum[(n,)](x, out, x.numel(), BLOCK=BLOCK); x = out; nivoi.append(n)
    return x.item(), nivoi

if __name__ == "__main__":
    print("\n2) Triton, BLOCK=1024 (interpreter)")
    for N in (1, 1000, 1025, 1_000_003):
        x = torch.rand(N); r, niv = reduce_sum(x, 1024); ref = x.double().sum().item()
        print(f"   N={N:8d} nivoi {niv}  relativna greška {abs(r-ref)/ref/2**-24:.2f} u")
