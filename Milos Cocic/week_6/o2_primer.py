"""Oblast 2, primer: host i GPU kao dve trake. Kernel pocinje kad je poslat I kad je prethodni gotov. Izmisljena trajanja (us)."""


def tok(host, gpu):
    h = g = ceka = 0.0
    for a, b in zip(host, gpu):
        h += a                                      # host zavrsi slanje
        ceka += max(h - g, 0.0)                     # GPU besposlen do tada
        g = max(h, g) + b
    return g, ceka


n = 1000
slucajevi = [("sitni kerneli, spor host", [30] * n, [5] * n), ("krupni kerneli", [30] * n, [100] * n),
             ("isti zbir, krupni na POCETKU", [30] * n, [300] * 100 + [1] * 900),
             ("isti zbir, krupni na KRAJU", [30] * n, [1] * 900 + [300] * 100)]
print(f"{'slucaj':32s}{'host ms':>9s}{'GPU ms':>8s}{'max':>7s}{'stvarno':>9s}{'GPU ceka':>10s}{'bez hosta':>11s}")
for ime, h, g in slucajevi:
    t, c = tok(h, g)
    t0, _ = tok([0] * n, g)                         # ono sto priblizno radi CUDA Graph
    print(f"{ime:32s}{sum(h) / 1e3:9.1f}{sum(g) / 1e3:8.1f}{max(sum(h), sum(g)) / 1e3:7.1f}{t / 1e3:9.1f}{c / 1e3:10.1f}{t0 / 1e3:11.1f}")
