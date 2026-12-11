import math
BW = 240e9                                   # izmereni DRAM protok T4 [B/s]
ai = lambda bm, bn, s: 2*bm*bn/((bm+bn)*s)   # AI tile-a [FLOP/B]

print("(a) FP32, tile 128x64: AI =", round(ai(128,64,4),2))
for f in (690e6, 870e6):
    peak = 2560*2*f
    print(f"   f={f/1e6:.0f} MHz: vrh {peak/1e12:.2f} TF, ops:byte = {peak/BW:.1f}"
          f"  -> {'compute' if ai(128,64,4) > peak/BW else 'memory'}-bound;"
          f"  64x64 (AI 16): {'compute' if ai(64,64,4) > peak/BW else 'memory'}-bound")
# isto kao vreme za GEMM 4096^3
n = 4096; flop = 2*n**3
for bm, bn in ((128,64), (64,64)):
    byt = n**3*4*(1/bn + 1/bm)
    print(f"   n=4096 {bm}x{bn}: T_mem = {byt/BW*1e3:5.1f} ms | T_comp = {flop/(2560*2*870e6)*1e3:.1f} ms (870 MHz) / {flop/(2560*2*690e6)*1e3:.1f} ms (690 MHz)")

print("\n(b) FP16, tile 128x64: AI =", round(ai(128,64,2),2))
for tf in (27e12, 15e12):
    ob = tf/BW; Bmin = 2*ob           # kvadrat: AI = 2B^2/(2B*2) = B/2
    print(f"   {tf/1e12:.0f} TF: ops:byte = {ob:.1f} -> {'memory' if ai(128,64,2) < ob else 'compute'}-bound,"
          f" dostižno {ai(128,64,2)*BW/1e12:.1f} TF; kvadratni tile B >= {Bmin:.0f} -> {2**math.ceil(math.log2(Bmin))}")
