"""Nedelja 4, Pitanje 1: srednja vrednost u više CTA-ova. Šta je dovoljno stanje?"""
import os
os.environ.setdefault("TRITON_INTERPRET", "1")
import torch, triton, triton.language as tl

@triton.jit
def partial_state(x_ptr, sum_ptr, cnt_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK); m = off < N
    tl.store(sum_ptr + pid, tl.sum(tl.load(x_ptr + off, mask=m, other=0.0), axis=0))
    tl.store(cnt_ptr + pid, tl.sum(m.to(tl.int32), axis=0))     # broj STVARNIH elemenata

def state(x, B):
    n = -(-x.numel() // B); s = torch.empty(n); c = torch.empty(n, dtype=torch.int32)
    partial_state[(n,)](x, s, c, x.numel(), BLOCK=B); return s, c

B = 256
for ime, x in {"sve jedinice": torch.ones(1000),
               "0 pa 1 u repu": torch.cat([torch.zeros(768), torch.ones(232)])}.items():
    s, c = state(x, B)
    print(f"{ime:14s} sume={s.tolist()} brojevi={c.tolist()}")
    print(f"   tacno {x.double().mean():.6f} | (a) suma/BLOCK {(s/B).mean():.6f} | (b) prosek proseka {(s/c).mean():.6f} | (c) Σsuma/Σbroj {s.sum()/c.sum():.6f}")
