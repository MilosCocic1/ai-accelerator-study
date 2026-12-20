"""Oblast 4: sta skracuje korak, a sta ne? Dve trake, host i GPU. Trajanja su POJEDNOSTAVLJENA (jednaka po kernelu), zbirovi iz Nedelje 6.

Kernel pocinje kad je poslat I kad je prethodni gotov. Sync: host ceka da GPU zavrsi sve poslato.
"""


def korak(host, gpu, n, sync_na=0):
    h = g = 0.0
    for i in range(n):
        h += host
        g = max(h, g) + gpu
        if sync_na and (i + 1) % sync_na == 0: h = g
    return max(h, g) / 1e3


D = dict(host=27.2e3 / 1157, gpu=6.0e3 / 1157, n=1157)          # decode FP32 B1
P = dict(host=35.0e3 / 1225, gpu=73.3e3 / 1225, n=1225)         # prefill FP32 B4; host je pretpostavljen
h_novo = (27.2e3 - 305 * 18.9) / 852
print("decode, batch 1 (ceka se host)")
a = korak(**D)
for ime, t in (("original", a), ("GPU 2x brzi, isti pozivi", korak(D["host"], D["gpu"] / 2, D["n"])),
               ("305 poziva manje, po 18,9 us", korak(h_novo, D["gpu"], 852)), ("original + sync posle svakog sloja", korak(**D, sync_na=1157 // 30))):
    print(f"   {ime:36s}{t:7.2f} ms   {a / t:5.2f}x")
print("prefill, batch 4 (ceka se GPU)")
b = korak(**P)
for ime, t in (("original", b), ("original + sync posle svakog sloja", korak(**P, sync_na=1225 // 30))):
    print(f"   {ime:36s}{t:7.2f} ms   {b / t:5.2f}x")
