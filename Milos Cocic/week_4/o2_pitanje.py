"""Nedelja 4, Pitanje 2: softmax nad n=50 000 jednakih logita, suma u FP16."""
import numpy as np
F16, F32 = np.float16, np.float32
def petlja(e, dt): return np.cumsum(e, dtype=dt)[-1]
def stablo(e, dt):
    e = e.astype(dt)
    while e.size > 1:
        if e.size % 2: e = np.append(e, dt(0))
        e = e[0::2] + e[1::2]
    return e[0]
def softmax(x, suma, dt):
    e = np.exp(x - x.max()); s = suma(e, dt)
    return s, (e.astype(dt) / s).astype(F16)
if __name__ == "__main__":
    n = 50_000; rng = np.random.default_rng(0)
    for ime, x in (("jednaki", np.zeros(n, F16)), ("slucajni N(0,1)", rng.standard_normal(n).astype(F16))):
        r = np.exp(x.astype(float) - float(x.max())); tacno = r.sum(); r /= tacno
        print(f"{ime}: tacan imenilac {tacno:.1f}, g[0] {r[0]:.4e}")
        for opis, s, dt in (("petlja FP16", petlja, F16), ("stablo FP16", stablo, F16), ("petlja FP32", petlja, F32)):
            S, g = softmax(x, s, dt)
            print(f"   {opis}: imenilac {float(S):9.1f}  g[0] {g[0]:.4e}  Σg {g.astype(float).sum():8.4f}  konacno {np.isfinite(g).all()}")
    x = np.zeros(n, F16)
    print("pomeraj +100, isti izlaz:", np.array_equal(softmax(x, petlja, F16)[1], softmax(x + F16(100), petlja, F16)[1]))
    g = softmax(x, petlja, F16)[1]
    print("provera Σg=1 sabrana u FP16 petljom:", petlja(g, F16), "| np.sum(FP16):", g.sum())
    for m in (65_504, 65_519, 65_520, 131_072):
        with np.errstate(over="ignore"): print(f"stablo FP16, n={m}: {stablo(np.ones(m, F16), F16)}")
