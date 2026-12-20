"""Oblast 1: sta fuzija uklanja? Broji pozive i bajtove JEDNE norme u prefill-u. CPU, bez modela sa mreze.

  python o1_primer.py

Izbrojano: operatori i bajtovi koje stvarni LlamaRMSNorm.forward cita i pise (transformers 5.27.1).
Racun:     vreme = bajtovi / DRAM protok, i pozivi x 19 us. To NIJE merenje.
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.models.llama.modeling_llama import LlamaRMSNorm

DRAM = 238e9      # B/s, izmereno u Nedelji 4
POZIV = 19.0      # host us po uklonjenom operatoru, izmereno u Nedelji 6 (o4_host.py)


class Bajtovi(TorchDispatchMode):
    """Za svaki operator: koliko bajtova cita (ulazni tenzori) i pise (izlaz)."""
    def __init__(self):
        super().__init__(); self.red = []
    def __torch_dispatch__(self, f, t, a=(), k=None):
        z = f(*a, **(k or {}))
        self.red.append((f._overloadpacket.__name__, sum(x.nbytes for x in a if isinstance(x, torch.Tensor)), z.nbytes))
        return z


def prikazi(dtype, B, S, N=576):
    x, norma = torch.randn(B, S, N, dtype=dtype), LlamaRMSNorm(N, 1e-5).to(dtype)
    with torch.no_grad(), Bajtovi() as b:
        norma(x)
    print(f"\n{str(dtype)[6:]}, ulaz ({B}, {S}, {N}) = {x.nbytes / 2**20:.2f} MiB")
    print(f"  {'operator':10s}{'cita KiB':>10s}{'pise KiB':>10s}{'prolaza':>9s}")
    for ime, c, p in b.red:
        print(f"  {ime:10s}{c / 1024:10.1f}{p / 1024:10.1f}{(c + p) / x.nbytes:9.2f}")
    staro = sum(c + p for _, c, p in b.red)
    novo = 3 * x.nbytes + norma.weight.nbytes + B * S * 4      # layer_norm_kernel.cu: X dvaput, Y jednom, tezina, rstd (FP32)
    n = len(b.red)
    print(f"  staro:  {n} poziva, {staro / x.nbytes:.2f} prolaza")
    print(f"  fused:  1 poziv,  {novo / x.nbytes:.2f} prolaza (iz koda)")
    print(f"  racun ustede po normi: DRAM {(staro - novo) / DRAM * 1e6:.1f} us GPU vremena, pozivi {(n - 1) * POZIV:.0f} us host vremena")


if __name__ == "__main__":
    print("prefill, batch 4, 256 tokena")
    prikazi(torch.float32, 4, 256)
    prikazi(torch.float16, 4, 256)
