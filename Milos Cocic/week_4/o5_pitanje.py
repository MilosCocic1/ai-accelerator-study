"""Nedelja 4, Pitanje 5: uloga eps u LayerNorm-u (FP32, n = 4096)."""
import os, torch
if not torch.cuda.is_available(): os.environ["TRITON_INTERPRET"] = "1"
from norm_triton import layer_norm
D = "cuda" if torch.cuda.is_available() else "cpu"; n = 4096
for v in (5.0, 0.1):
    x = torch.full((1, n), v, device=D)
    for eps in (0.0, 1e-5):
        print(f"svi {v}: eps={eps:g}  F.layer_norm {torch.nn.functional.layer_norm(x, (n,), eps=eps)[0, 0].item():.3g}   Triton {layer_norm(x, eps=eps)[0, 0].item():.3g}")
z = torch.randn(1, n, generator=torch.Generator().manual_seed(0)).to(D)
for s in (1, 1e-1, 1e-2, 3.16e-3, 1e-3, 1e-4):
    print(f"σ={s:<8g} izlazna σ {layer_norm(z * s).std().item():.4f}   formula {s / (s * s + 1e-5) ** .5:.4f}")
