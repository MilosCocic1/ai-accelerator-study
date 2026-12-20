"""Oblast 3, primer: zasto batch ne razdvaja compute od memorije, a takt razdvaja. Izmisljen posao, isto vreme na pocetku."""
from roofline import osetljivost

F0 = 1000
compute = lambda B, f: 70.0 * B * F0 / f          # racunanje prati takt jezgra
memorija = lambda B, f: 70.0 * B                  # DRAM ima svoj takt
pola = lambda B, f: (35.0 * F0 / f + 35.0) * B    # pola kernela jedno, pola drugo
print(f"{'':12s}{'B=1':>8s}{'B=2':>8s}{'odnos':>8s}{'takt -20%':>12s}{'odnos':>8s}{'osetljivost':>13s}")
for ime, t in (("compute", compute), ("memorija", memorija), ("pola-pola", pola)):
    f = [700, 800, 900, 1000]
    print(f"{ime:12s}{t(1, F0):8.1f}{t(2, F0):8.1f}{t(2, F0) / t(1, F0):8.2f}{t(1, 800):12.1f}{t(1, 800) / t(1, F0):8.2f}{osetljivost(f, [t(1, x) for x in f])[0]:13.2f}")
