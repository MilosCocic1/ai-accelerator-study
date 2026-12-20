"""Oblast 6: koliko bi koji kandidat doneo CELOM zahtevu. Racun iz izmerenih T4 brojeva (t4_rezultati/), nista se ne meri.

Zahtev: FP32, eager, batch 1, 256 ulaznih i 32 izlazna tokena.  E2E = TTFT + 31 x ITL
Odnosi su iz ISTOG pokretanja; primenjuju se na ceo ITL, pa su E2E brojevi optimisticni (argmax i prenos tokena se ne ubrzavaju).
"""
TTFT, ITL, N = 43.1, 36.6, 32                                           # o1_cilj.txt, p50
HOST, OP_US = 27.19, 18.9                                               # o4_host.txt: host ms, us po uklonjenom RMSNorm operatoru


def e2e(ttft=1.0, itl=1.0):
    return TTFT * ttft + (N - 1) * ITL * itl


K = [("A  compile + staticki kes (decode)", "izmeren korak", 1, 13.60 / 36.37),
     ("B  RMSNorm u jednom kernelu, eager", "racun", 1, 1 - (366 - 61) * OP_US / 1e3 / HOST),
     ("C  CUDA Graph povrh A", "gornja granica", 1, 5.65 / 36.37),
     ("D  matmul na 97% plafona (prefill)", "gornja granica", 1 - 0.12, 1)]
print(f"sada: E2E = {TTFT} + {N - 1} x {ITL} = {e2e():.0f} ms; TTFT je {TTFT / e2e():.1%}\n")
print(f"{'kandidat':38s}{'osnov':>16s}{'TTFT':>7s}{'ITL':>7s}{'E2E ms':>9s}{'ubrzanje E2E':>14s}")
for ime, osn, a, b in K:
    print(f"{ime:38s}{osn:>16s}{1 / a:6.2f}x{1 / b:6.2f}x{e2e(a, b):9.0f}{e2e() / e2e(a, b):13.2f}x")
print(f"\nda TTFT nestane potpuno: {e2e() / e2e(0):.2f}x")
print(f"B u FP16: 8 operatora -> 1, {(488 - 61) * 19.0 / 1e3:.1f} od 29.96 ms hosta, korak {1 / (1 - (488 - 61) * 19.0 / 1e3 / 29.96):.2f}x")
print(f"A se isplati posle {43.5e3 / (36.37 - 13.60):.0f} tokena (kompilacija 43.5 s)")
