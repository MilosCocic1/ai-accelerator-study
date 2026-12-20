"""Nedelja 4, Oblast 3: fused softmax u Tritonu. Jedan red = jedan blok (n <= MAX_BLOCK).
Račun i akumulator su FP32 bez obzira na ulaz; izlaz se zaokružuje jednom."""
import torch
import triton
import triton.language as tl

MAX_BLOCK = 32768      # širi red ne staje u jedan blok -> online softmax (Oblast 6)


@triton.jit
def softmax_kernel(x_ptr, y_ptr, stride_xr, stride_xc, stride_yr, M, N, BLOCK: tl.constexpr):
    step = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    for row in range(tl.program_id(0), M, step):                 # CTA uzima svaki step-ti red
        x = tl.load(x_ptr + row * stride_xr + cols * stride_xc, mask=mask, other=-float("inf"))
        x = x.to(tl.float32)
        e = tl.exp(x - tl.max(x, axis=0))
        y = e / tl.sum(e, axis=0)
        tl.store(y_ptr + row * stride_yr + cols, y, mask=mask)


def softmax(x, num_programs=None, num_warps=8):
    """Softmax po poslednjoj osi za 2D tenzor (i nekontinualan view)."""
    if x.ndim != 2:
        raise ValueError("očekujem 2D tenzor")
    M, N = x.shape
    if N > MAX_BLOCK:
        raise ValueError(f"N={N} > {MAX_BLOCK}: red ne staje u jedan blok")
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    if M == 0 or N == 0:
        return y
    P = min(M, num_programs or 320)                               # 40 SM × 8 CTA po SM
    softmax_kernel[(P,)](x, y, x.stride(0), x.stride(1), N, M, N,
                         BLOCK=triton.next_power_of_2(N), num_warps=num_warps)
    return y


def softmax_naive(x):
    """Isti račun, ali svaka operacija je poseban PyTorch kernel (za poređenje)."""
    m = x.amax(-1, keepdim=True)
    z = x - m
    e = torch.exp(z)
    s = e.sum(-1, keepdim=True)
    return e / s


@triton.jit
def softmax_online_kernel(x_ptr, y_ptr, stride_xr, stride_xc, stride_yr, M, N, BLOCK: tl.constexpr):
    """Red proizvoljne širine, tile po tile. Stanje (m, s) = (max, Σ exp(x - m)) u dva registra po redu.
    Prolaz 1: čita x, gradi stanje. Prolaz 2: čita x opet, upisuje y."""
    LOW: tl.constexpr = -3.4028234663852886e38              # najmanji konačan FP32
    for row in range(tl.program_id(0), M, tl.num_programs(0)):
        xr, yr = x_ptr + row * stride_xr, y_ptr + row * stride_yr
        m, s = LOW, 0.0
        for c0 in range(0, N, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            x = tl.load(xr + cols * stride_xc, mask=cols < N, other=-float("inf")).to(tl.float32)
            tm = tl.maximum(tl.max(x, axis=0), LOW)         # ceo tile -inf: max mora ostati KONAČAN
            ts = tl.sum(tl.exp(x - tm), axis=0)
            mn = tl.maximum(m, tm)
            s = s * tl.exp(m - mn) + ts * tl.exp(tm - mn)   # oba dela na zajednički max
            m = mn
        for c0 in range(0, N, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            x = tl.load(xr + cols * stride_xc, mask=cols < N, other=-float("inf")).to(tl.float32)
            tl.store(yr + cols, tl.exp(x - m) / s, mask=cols < N)


def softmax_online(x, block=4096, num_programs=None, num_warps=8):
    if x.ndim != 2:
        raise ValueError("očekujem 2D tenzor")
    M, N = x.shape
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    if M and N:
        softmax_online_kernel[(min(M, num_programs or 320),)](x, y, x.stride(0), x.stride(1), N, M, N, BLOCK=block, num_warps=num_warps)
    return y
