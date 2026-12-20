"""Oblast 5, primer: zbir trajanja kernela nije mera posla kad se takt menja. Izmisljen posao, isti broj ciklusa."""
from roofline import osetljivost

ciklusa, dram_ms = 18.0, 3.0                                             # 18 miliona ciklusa jezgra + 3 ms koje takt ne menja
t = lambda mhz: ciklusa * 1e3 / mhz + dram_ms
print(f"{'':34s}{'takt':>6s}{'zbir ms':>9s}")
for ime, f in (("A: GPU cesto ceka host, hladan", 1500), ("B: GPU stalno radi, limit snage", 1000), ("A, zakljucan takt", 900), ("B, zakljucan takt", 900)):
    print(f"{ime:34s}{f:6d}{t(f):9.1f}")
print(f"slobodan takt: B / A = {t(1000) / t(1500):.2f}   zakljucan takt: B / A = {t(900) / t(900):.2f}   (posao je isti)")
