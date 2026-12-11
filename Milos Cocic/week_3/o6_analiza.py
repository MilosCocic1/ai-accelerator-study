"""Analiza tile sweep-a sa T4 (t4_rezultati/6_o6_sweep_phases.txt): AI, izlazi po niti, takt po varijanti."""
import math, re, statistics as st, sys
path = sys.argv[1] if len(sys.argv) > 1 else "t4_rezultati/6_o6_sweep_phases.txt"
txt = open(path).read()
for blk in txt.split("=== M=")[1:]:
    N = int(blk.split()[0]); rows = []
    for m in re.finditer(r"\s*(\d+)x(\d+)\s*x(\d+)\s*w(\d): +([\d.]+) TF \| Triton/cuBLAS ([\d.]+).*?takt (\d+) \(cuBLAS (\d+)\).*?model q (\d+)%", blk):
        BM, BN, BK, W, tf, r, mt, mc, q = m.groups()
        BM, BN, W = int(BM), int(BN), int(W)
        rows.append(dict(tf=float(tf), r=float(r), mt=int(mt), mc=int(mc), q=int(q) / 100,
                         ai=2 * BM * BN / ((BM + BN) * 4), opt=BM * BN // (32 * W)))
    print(f"\nN={N}: {len(rows)} konfiguracija")
    for key, lab in (("ai", "AI tile-a"), ("opt", "izlaza po niti"), ("q", "model q")):
        print(f"  {lab}:")
        for v in sorted({x[key] for x in rows}):
            rs = [x["r"] for x in rows if x[key] == v]
            print(f"    {v:6.2f}: najbolji odnos {min(rs):.2f}, median {st.median(rs):.2f} (n={len(rs)})")
    d = [x["mt"] - x["mc"] for x in rows if x["mc"] > 0]
    print(f"  takt Triton − cuBLAS: median {st.median(d):+.0f} MHz, pozitivno u {sum(v > 0 for v in d)}/{len(d)}")
    cub = [x["tf"] * x["r"] / (2560 * 2 * x["mc"] * 1e6 / 1e12) for x in rows if x["mc"] > 0]
    print(f"  cuBLAS % FP32 vrha na svom taktu: median {st.median(cub):.0%}, min {min(cub):.0%}, max {max(cub):.0%}"
          f"  (> 100% = takt po slotu nije precizan)")
