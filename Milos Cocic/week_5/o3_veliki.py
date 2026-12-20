"""Gde je ona velika vrednost? Cita samo referenca/golden.pt i ulazi.pt, GPU ne treba."""
import sys
import torch

D = sys.argv[1] if len(sys.argv) > 1 else "referenca"
H = torch.load(f"{D}/golden.pt", weights_only=True)["slojevi"]
print("sloj     max|h|  token  kanal   vrednosti > max/10   tokena   kanala   udeo max-a u kvadratu norme")
for i, h in enumerate(H):
    a = h[0].abs().double()
    t, k = divmod(a.argmax().item(), a.shape[1])
    v = (a > a.max() / 10).nonzero()
    print(f"{i:4d} {a.max():10.1f} {t:6d} {k:6d} {len(v):15d} {len(v[:, 0].unique()):12d} {len(v[:, 1].unique()):8d} {(a.max() ** 2 / (a ** 2).sum()).item():18.2%}")
