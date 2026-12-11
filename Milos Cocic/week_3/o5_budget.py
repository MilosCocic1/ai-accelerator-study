"""Koliko je granica "zdrava" (nikad ne pada ispravan kod) i "osetljiva" (hvata bug-ove)?"""
import numpy as np
from numerika import dot_sequential, dot_blocked, matmul_bound, U32, U16
rng = np.random.default_rng(1)
n = 2000
print(f"{'slučaj':44s} {'K':>6} {'max err/granica':>16}  presuda")
for K in (64, 1024, 4096):
    for dist in ("randn", "uniform>0"):
        g = (lambda s: rng.standard_normal(s)) if dist == "randn" else (lambda s: rng.random(s))
        for in_dt, out_dt, out_u in ((np.float32, np.float32, U32), (np.float16, np.float16, U16)):
            a, b = g((n, K)).astype(in_dt), g((n, K)).astype(in_dt)
            ref = (a.astype(np.float64) * b).sum(1)
            s = (np.abs(a.astype(np.float64)) * np.abs(b)).sum(1)
            lim = matmul_bound(s, np.abs(ref), K, out_u)
            cases = {"ispravno (sekvencijalno)": dot_sequential(a, b).astype(out_dt),
                     "ispravno (blokovano BK=32)": dot_blocked(a, b, 32).astype(out_dt)}
            if in_dt == np.float16:
                cases["BUG: akumulator FP16"] = dot_sequential(a, b, np.float16)
            else:
                to_bf16 = lambda x: (x.view(np.uint32) & 0xFFFF0000).view(np.float32)   # odsecanje na BF16
                cases["BUG: ulazi tiho u BF16"] = dot_sequential(to_bf16(a), to_bf16(b))
            for name, c in cases.items():
                r = (np.abs(c.astype(np.float64) - ref) / lim).max()
                ok = r <= 1
                verdict = ("prolazi" if ok else "PADA") + ("  ✔" if ok != name.startswith("BUG") else "  ✘ POGREŠNO")
                print(f"{dist:9s} {np.dtype(in_dt).name:7s} {name:27s} {K:>6} {r:>16.3f}  {verdict}")
