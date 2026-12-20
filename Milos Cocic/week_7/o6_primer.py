"""Oblast 6: koja provera moze da bude trajna kapija? Simulacija ponovljenih merenja; ulaz su izmereni odnosi po rundama (Oblast 4, FP32 B1).

Pretpostavka: runde su nezavisne i priblizno normalne, sredina 1,169, p10-p90 = 1,135-1,200. Razlika izmedju Colab sesija NIJE ukljucena.
"""
import random, statistics
random.seed(0)
MED, SIG, RUNDI, PONOVI = 1.169, (1.200 - 1.135) / 2.563, 30, 20_000
m = [statistics.median(random.gauss(MED, SIG) for _ in range(RUNDI)) for _ in range(PONOVI)]
print(f"ista izmena, {PONOVI} zamisljenih merenja po {RUNDI} rundi: median odnosa {min(m):.3f} - {max(m):.3f}")
for ime, prag in (("ITL kraci bar 15% (>= 1,176x)", 1 / .85), ("ITL kraci bar 10% (>= 1,111x)", 1 / .90)):
    print(f"   kapija '{ime}': prodje {sum(x >= prag for x in m) / PONOVI:6.1%} merenja")
print("   kapija 'kernela == 852': broj se ne menja izmedju merenja, pa prodje ili 0% ili 100%")
