"""Nedelja 4, Oblast 2: kolika greška ostaje u stabilnom softmax-u (CPU, NumPy)."""
import numpy as np
from numerika import U32, U16, softmax_fp, softmax_ref64, softmax_bound
rng = np.random.default_rng(0)

print("1) tri formule u FP16, n = 10, max|g - ref|/u16 i |Σg - 1|/u16 (median 2000 nizova)")
def f_naive(x):  e = np.exp(x); return e / np.cumsum(e, -1, dtype=x.dtype)[..., -1:]
def f_shift(x):  return softmax_fp(x, x.dtype)
def f_nodiv(x):
    m = x.max(-1, keepdims=True); e = np.exp(x - m)
    return np.exp(x - (m + np.log(np.cumsum(e, -1, dtype=x.dtype)[..., -1:])))
for opseg in (5, 20, 1000):
    x = rng.uniform(-opseg / 2, opseg / 2, (2000, 10)).astype(np.float16); ref = softmax_ref64(x)
    for ime, f in (("naivna", f_naive), ("sa pomerajem", f_shift), ("bez deljenja", f_nodiv)):
        with np.errstate(all="ignore"):
            g = f(x).astype(np.float64)
        bad = ~np.isfinite(g).all(-1); ok = ~bad
        s = f"{np.median(np.abs(g-ref).max(-1)[ok])/U16:6.2f}  {np.median(abs(g.sum(-1)-1)[ok])/U16:6.2f}" if ok.any() else "   -       -  "
        print(f"   opseg {opseg:5d}  {ime:13s} {s}   nan/inf: {bad.mean():.0%}")

print("\n2) gde nastaje greška: x = [m, m-t], FP32, element g_2 (20000 uzoraka, m iz [0,1))")
for t in (1, 10, 50, 80):
    m = rng.uniform(0, 1, 20000); v = np.stack([m, -t - rng.uniform(0, 1, 20000)], 1).astype(np.float32)
    g = softmax_fp(v); r = softmax_ref64(v); d = np.abs(g - r)[:, 1]
    print(f"   t~{t:3d}  relativna med/max {np.median(d/r[:,1])/U32:6.2f} / {np.max(d/r[:,1])/U32:6.2f} u   apsolutna max {d.max():.1e}   (g_2 ~ {np.exp(-t-1):.0e})")

print("\n3) underflow FP32 i FP16: exp(-t)")
with np.errstate(all="ignore"):
    for t in (5, 10, 17, 18, 87, 88, 103, 104):
        print(f"   t={t:4d}  FP16 {np.exp(np.float16(-t)):.3e}   FP32 {np.exp(np.float32(-t)):.3e}   tacno {np.exp(-float(t)):.3e}")

print("\n4) softmax_bound: max greška/granica (mora < 1), i bug: ceo racun u FP16 umesto FP32")
for n in (1, 7, 781, 4096):
    for ops in (1, 20, 200):
        x = (rng.standard_normal((64, n)) * ops).astype(np.float32); b = softmax_bound(x); r = softmax_ref64(x)
        e = (np.abs(softmax_fp(x) - r) / b).max()
        x16 = x.astype(np.float16); b16 = softmax_bound(x16, out_u=U16); r16 = softmax_ref64(x16)
        ok = (np.abs(softmax_fp(x16, np.float32).astype(np.float16) - r16) / b16).max()
        bug = (np.abs(softmax_fp(x16, np.float16) - r16) / b16).max()
        print(f"   n={n:5d} ops={ops:4d}  FP32 {e:.3f} | FP16 ulaz/izlaz, FP32 racun {ok:.3f} | BUG sve u FP16 {bug:8.2f}")
