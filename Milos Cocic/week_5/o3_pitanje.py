"""Pitanje 3: jedan kanal ~1000 je tacan, ostalih 575 (reda 1) su pogresno 0."""
import torch
from metrike_t import mere

r = torch.randn(256, 576, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
r[:, 7] += 1000
x = torch.zeros_like(r)
x[:, 7] = r[:, 7]
sc = (r - r.mean()) ** 2
print(f"udeo velikog kanala u varijansi: {(sc[:, 7].sum() / sc.sum()).item():.4%}")
for k, v in mere(x, r).items():
    print(f"{k:10s} {v:.6f}")
