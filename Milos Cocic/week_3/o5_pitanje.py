import numpy as np
from numerika import dot_sequential, matmul_bound, U32
rng = np.random.default_rng(2)
bf = lambda x: (x.view(np.uint32) & 0xFFFF0000).view(np.float32)       # tihi bug: ulazi odsečeni na BF16
n = 400
lam = np.sqrt(2 * np.log(8 * 65536 / 1e-6))                              # λ za C 256x256, δ = 1e-6 (numoracle)
print(f"λ = {lam:.2f}\n")
print(f"{'podaci':9s} {'K':>6} | {'ispravno: max g/det':>20} {'max g/prob':>11} {'median [u]':>11} | "
      f"{'BUG: max g/det':>15} {'max g/prob':>11} {'median [u]':>11}")
for dist, Ks in (("randn", (1024, 4096, 8192, 16384)), ("uniform>0", (4096, 16384))):
    for K in Ks:
        g = rng.standard_normal if dist == "randn" else rng.random
        a, b = g((n, K)).astype(np.float32), g((n, K)).astype(np.float32)
        ref = (a.astype(np.float64) * b).sum(1); s = (np.abs(a.astype(np.float64)) * np.abs(b)).sum(1)
        det = matmul_bound(s, np.abs(ref), K, U32)
        prob = lam * np.sqrt(K) * U32 * s + U32 * np.abs(ref)               # probabilistička granica (Higham–Mary)
        row = f"{dist:9s} {K:>6} |"
        for c in (dot_sequential(a, b), dot_sequential(bf(a), bf(b))):
            e = np.abs(c.astype(np.float64) - ref)
            row += f" {(e/det).max():>20.3f} {(e/prob).max():>11.3f} {np.median(e/s)/U32:>11.2f} |"
        print(row)
