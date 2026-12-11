"""Analiza T4 sweep-a iz o4_t4.py: koji model kvantizacije bolje opisuje merenje?"""
import math, statistics
from quant import quantization
# (N, TF 64x64, TF 128x64) sa T4 (Colab, 2026-12-09), K = 2048, FP32
data = [(512,1.56,1.50),(544,1.31,1.04),(576,1.80,1.14),(608,2.00,2.17),(640,2.97,2.40),(672,2.69,2.70),
(704,2.93,2.98),(736,3.21,3.29),(768,3.45,3.49),(800,3.17,2.73),(832,3.48,3.09),(864,3.59,3.10),(896,3.77,3.21),
(928,3.42,3.31),(960,3.46,3.55),(992,3.30,3.03),(1024,3.50,3.16),(1056,3.33,3.32),(1088,3.40,3.47),(1120,3.37,3.21),
(1152,3.54,3.26),(1184,3.35,3.25),(1216,3.54,3.51),(1248,3.43,3.56),(1280,3.57,3.73),(1312,3.34,3.44),(1344,3.48,3.49),
(1376,3.44,3.39),(1408,3.46,3.50),(1440,3.35,3.52),(1472,3.50,3.64),(1504,3.46,3.46),(1536,3.50,3.55),(1568,3.43,3.40),(1600,3.59,3.49)]
tiles = {"64x64": (64, 64, 32, 3), "128x64": (128, 64, 32, 2)}

def model_wave(N, BM, BN, BK, occ):          # model A: talas = occ·40 CTA-ova (Oblast 4)
    return quantization(N, N, 2048, BM, BN, BK, occ)[3]

def model_sm(N, BM, BN, BK, occ):            # model B: SM deli svoj protok na CTA-ove koje ima;
    t, k, _, _, ctas, _ = quantization(N, N, 2048, BM, BN, BK, occ)   # usamljen CTA dobija ceo SM
    per_sm = ctas / 40
    return t * k * per_sm / math.ceil(per_sm)

def corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    return sum((a-mx)*(b-my) for a, b in zip(x, y)) / math.sqrt(sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))

for col, (name, cfg) in enumerate(tiles.items(), start=1):
    pts = [d for d in data if d[0] >= 640]                 # N < 640: zagrevanje + overhead dominira
    tf = [d[col] for d in pts]
    for mname, m in (("A: talas = occ·40", model_wave), ("B: SM-granularnost", model_sm)):
        pred = [m(d[0], *cfg) for d in pts]
        scale = statistics.median(t / p for t, p in zip(tf, pred))   # jedan parametar: "TF pri 100%"
        rmse = math.sqrt(statistics.mean((t - scale * p) ** 2 for t, p in zip(tf, pred)))
        print(f"{name:7s} {mname:20s}: korelacija {corr(pred, tf):+.2f}, TF@100% = {scale:.2f}, RMSE = {rmse:.2f} TF")
    print(f"{name:7s} šum: TF median {statistics.median(tf):.2f}, IQR "
          f"{statistics.quantiles(tf, n=4)[2]-statistics.quantiles(tf, n=4)[0]:.2f} TF\n")

print("zubi testere 128x64 (N gde model A skače naniže):")
for N in (800, 1120):
    for d in data:
        if d[0] in (N - 32, N):
            print(f"  N={d[0]}: izmereno {d[2]:.2f} TF | A {model_wave(d[0], *tiles['128x64']):.0%} | B {model_sm(d[0], *tiles['128x64']):.0%}")
