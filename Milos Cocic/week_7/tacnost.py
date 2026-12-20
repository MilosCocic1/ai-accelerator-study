"""Provera same norme prema FP64. Granica je izvedena PRE merenja, iz broja zaokruzivanja.

FP16 (u = 2^-11):  ceo racun je u FP32, izlaz se zaokruzi jednom        -> greska po elementu <= 1,01 u
                   stara verzija zaokruzuje dvaput; prvi rezultat moze biti subnormalan, pa se
                   njegova greska u pomnozi tezinom (kod nas do 1,5)     -> <= (1 + 1,5) u, sa rezervom 2,53 u
FP32 (u = 2^-24):  zbir 576 kvadrata kroz stablo (~16 sabiranja + kvadrat), upola zbog korena  ~8,5 u
                   + eps 0,5 u + rsqrt do 4 u + dva mnozenja 2 u = 15 u                        -> <= 16 u
Izlazi ispod najmanjeg normalnog broja porede se apsolutno (pola koraka, odnosno ceo za staru verziju).
"""
import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

N, EPS = 576, 1e-5
GRANICA = {("fused", torch.float32): 16, ("original", torch.float32): 16, ("fused", torch.float16): 1.01, ("original", torch.float16): 2.53}


def ulazi(dt, dev):
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, N, generator=g)
    vel = r(1, 8); vel[0, 0, 507] = 19453.
    max_ = r(1, 2); max_[0, 0, 3] = 65504.
    d = {"jedan token": r(1, 1), "batch": r(4, 37), "19 453 u jednom kanalu": vel, "65 504 u jednom kanalu": max_, "svi elementi 3e4": torch.full((1, 1, N), 3e4),
         "nule": torch.zeros(1, 3, N), "sigma 1e-2": r(1, 8) * 1e-2, "sigma 1e-3": r(1, 8) * 1e-3, "prosek 5": r(1, 8) + 5, "transponovan": r(N, 1)[..., :8].transpose(0, 2)}
    return {k: v.to(dev, dt) for k, v in d.items()}


def napravi(dt, dev):
    n = LlamaRMSNorm(N, EPS)
    n.weight.data = 0.5 + torch.rand(N, generator=torch.Generator().manual_seed(1))
    return n.to(dev, dt)


@torch.no_grad()
def greska_u(n, x):
    """Najveca greska po elementu, u jedinicama u; inf ako izlaz nije konacan."""
    z = n(x).double(); f = torch.finfo(x.dtype)
    if not z.isfinite().all(): return float("inf")
    xd = x.double()
    r = n.weight.double() * xd / (xd.pow(2).mean(-1, keepdim=True) + EPS).sqrt()
    return ((z - r).abs() / r.abs().clamp_min(f.tiny)).max().item() / (f.eps / 2)
