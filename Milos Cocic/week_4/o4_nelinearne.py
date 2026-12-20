"""Nedelja 4, Oblast 4: greska exp-a po modelu tl.exp (CPU). T4 provera: o4_t4.py"""
import numpy as np
from numerika import U32, L2E, exp_triton, softmax_fp, softmax_ref64
rng = np.random.default_rng(0)
print(f"log2(e) u FP32: {float(L2E):.10f}, relativna greska konstante {(float(L2E)-np.log2(np.e))/np.log2(np.e)/U32:+.2f} u")
print("\n1) relativna greska exp(z) u jedinicama u: median / max")
print("   |z|          NumPy exp        2^(z*log2e)")
for lo in (0.5, 1, 2, 4, 8, 16, 32, 64):
    hi = min(2 * lo, 87); z = -rng.uniform(lo, hi, 400_000).astype(np.float32); r = np.exp(z.astype(np.float64))
    f = lambda y: np.abs(y - r) / r / U32
    a, b = f(np.exp(z)), f(exp_triton(z))
    print(f"   [{lo:4}, {hi:3})   {np.median(a):5.2f} / {a.max():5.2f}    {np.median(b):6.2f} / {b.max():6.2f}")
print("\n2) ceo softmax, n=1000, N(0,1), median relativne greske:")
x = rng.standard_normal((256, 1000)).astype(np.float32); r = softmax_ref64(x)
for ime, e in (("NumPy exp", np.exp), ("2^(z*log2e)", exp_triton)):
    print(f"   {ime:12s} {np.median(np.abs(softmax_fp(x, exp=e) - r) / r) / U32:.2f} u")
print("   isto, ali suma u FP64 (da se vidi samo uticaj exp-a):")
for ime, e in (("NumPy exp", np.exp), ("2^(z*log2e)", exp_triton)):
    w = e(x - x.max(-1, keepdims=True)).astype(np.float64); g = (w / w.sum(-1, keepdims=True)).astype(np.float32)
    print(f"   {ime:12s} {np.median(np.abs(g - r) / r) / U32:.2f} u")
