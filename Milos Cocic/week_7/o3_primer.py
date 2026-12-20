"""Oblast 3: koja provera vidi koju gresku? Sama norma, FP16, CPU. Greska = odnos prema granici iz tacnost.py (preko 1 = pad)."""
import torch
import norma
from mutanti import MUTANTI, privremeno
from tacnost import GRANICA, greska_u, napravi, ulazi

print("1) FP32 ekstremi: norm([1e20, 1e20]) =", torch.tensor([1e20, 1e20]).norm().item(), "| u FP64:", f"{torch.tensor([1e20, 1e20]).double().norm().item():.4e}")
n = napravi(torch.float16, "cpu")
kol = ["batch", "19 453 u jednom kanalu", "sigma 1e-2", "prosek 5"]
X = ulazi(torch.float16, "cpu")
print("\n2) FP16, greska / granica\n" + f"{'':18s}" + "".join(f"{k:>25s}" for k in kol) + f"{'isfinite':>10s}")
for ime, f in {**norma.VERZIJE, **MUTANTI}.items():
    with privremeno(f), torch.no_grad():
        e = [greska_u(n, X[k]) / GRANICA["original" if ime == "original" else "fused", torch.float16] for k in kol]
        fin = all(n(X[k]).isfinite().all() for k in kol)
    print(f"{ime:18s}" + "".join(f"{x:17.2f} {'ok ' if x <= 1 else 'PAD':>7s}" for x in e) + f"{'ok' if fin else 'PAD':>10s}")
