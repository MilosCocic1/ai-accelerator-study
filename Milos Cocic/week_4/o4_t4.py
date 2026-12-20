"""Oblast 4: stvarna greška tl.exp i torch.exp, i subnormalni brojevi. Na T4 pravi hardver (⚠️);
bez GPU-a ide interpreter, koji koristi NumPy funkcije i NE pokazuje greške hardvera (samo provera da skripta radi)."""
import os
import torch
GPU = torch.cuda.is_available()
if not GPU: os.environ["TRITON_INTERPRET"] = "1"
import numpy as np, triton, triton.language as tl
from numerika import U32, exp_triton
D = "cuda" if GPU else "cpu"
print("uređaj:", torch.cuda.get_device_name() if GPU else "CPU interpreter (ne T4!)", "| triton", triton.__version__)

@triton.jit
def k_exp(x_ptr, y_ptr, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B); tl.store(y_ptr + o, tl.exp(tl.load(x_ptr + o)))
@triton.jit
def k_sqrt(x_ptr, y_ptr, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B); tl.store(y_ptr + o, tl.sqrt(tl.load(x_ptr + o)))
def run(k, x):
    y = torch.empty_like(x); k[(x.numel() // 1024,)](x, y, B=1024); return y.cpu().numpy()

rng = np.random.default_rng(0)
print("\n1) relativna greška exp(z), median / max u jedinicama u\n   |z|         torch.exp        tl.exp           model 2^(z·log2e)")
for lo in (0.5, 1, 2, 4, 8, 16, 32, 64):
    hi = min(2 * lo, 87); z = -rng.uniform(lo, hi, 2 ** 18).astype(np.float32); r = np.exp(z.astype(np.float64)); t = torch.from_numpy(z).to(D)
    f = lambda y: (lambda e: f"{np.median(e):5.2f} / {e.max():6.2f}")(np.abs(y - r) / r / U32)
    print(f"   [{lo:3}, {hi:2})  {f(torch.exp(t).cpu().numpy())}   {f(run(k_exp, t))}   {f(exp_triton(z))}")

print("\n2) subnormalni brojevi (najmanji normalan FP32 = 1,18e-38)")
pad = lambda v: torch.tensor(v + [1.0] * (1024 - len(v)), dtype=torch.float32, device=D)
v = [-86.0, -88.0, -95.0, -103.0]; x = pad(v)
for i, (a, b) in enumerate(zip(torch.exp(x)[:4].tolist(), run(k_exp, x)[:4])): print(f"   exp({v[i]:.0f})     torch {a:.3e}   tl {b:.3e}   tačno {np.exp(v[i]):.3e}")
v = [1e-36, 1e-38, 1e-40]; x = pad(v)
for i, (a, b) in enumerate(zip(torch.sqrt(x)[:3].tolist(), run(k_sqrt, x)[:3])): print(f"   sqrt({v[i]:.0e}) torch {a:.3e}   tl {b:.3e}   tačno {v[i] ** .5:.3e}")
