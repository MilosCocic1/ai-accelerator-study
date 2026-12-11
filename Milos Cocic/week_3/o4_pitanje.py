import math, itertools, numpy as np
N, K, BM, BN, occ = 1120, 2048, 128, 64, 2
base = math.ceil(N/BM) * math.ceil(N/BN)
tile_eff = N*N / (math.ceil(N/BM)*BM * math.ceil(N/BN)*BN)
print(f"(a) tile_eff = {tile_eff:.1%} (isto za svako S)")
for S in (1, 2, 3):
    ctas = base * S
    wA = ctas / (occ*40); wB = ctas / 40
    print(f"   S={S}: {ctas:3d} CTA | A: {wA:5.2f} talasa -> wave {wA/math.ceil(wA):4.0%}, ukupno {tile_eff*wA/math.ceil(wA):4.0%}"
          f" | B: {wB:5.2f} CTA/SM -> {wB/math.ceil(wB):4.0%}")

C = N*N*4
print(f"\n(b) jedan C u FP32 = {C/1e6:.2f} MB")
for S in (2, 3):
    ws = S*C + S*C + C          # upis delimičnih + čitanje + upis konačnog
    at = C + 2*S*C              # memset 0 + S puta read-modify-write
    print(f"   S={S}: workspace + redukcija: {ws/1e6:5.1f} MB (umesto {C/1e6:.1f}) -> +{(ws-C)/240e9*1e6:4.0f} us na 240 GB/s; "
          f"atomic: {at/1e6:5.1f} MB")
print(f"   sam GEMM: {2*N*N*K/1e9:.2f} GFLOP ≈ {2*N*N*K/3.5e12*1e3:.2f} ms na 3,5 TF; ulazi A i B: isti saobraćaj (deli se samo K)")

print("\n    redosled atomic_add-ova (C počinje od 0), FP32:")
rng = np.random.default_rng(3)
for S in (2, 3):
    p = (rng.standard_normal(S) * np.array([1e4, 1, 1e-3][:S])).astype(np.float32)
    res = set()
    for order in itertools.permutations(range(S)):
        c = np.float32(0)
        for i in order:
            c = np.float32(c + p[i])
        res.add(c.tobytes())
    print(f"   S={S}: {math.factorial(S)} redosleda -> {len(res)} različitih rezultata (bit-nivo)")

# mali M, N, veliki K: gde je split-K neophodan
for (m, n, k) in [(256, 256, 16384)]:
    ctas = math.ceil(m/BM)*math.ceil(n/BN)
    print(f"\nM=N={m}, K={k}: {ctas} CTA na 40 SM-ova -> {ctas/40:.0%} SM-ova radi; split-K S=5: {5*ctas} CTA = {5*ctas/40:.0%}")
