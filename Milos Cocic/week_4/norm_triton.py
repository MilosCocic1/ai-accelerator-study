"""Nedelja 4, Oblast 5: LayerNorm i RMSNorm u Tritonu (bez γ i β). Red = jedan blok. Račun u FP32, izlaz u tipu ulaza."""
import torch
import triton
import triton.language as tl

MAX_BLOCK = 32768


@triton.jit
def norm_kernel(x_ptr, y_ptr, stride_xr, stride_xc, stride_yr, M, N, eps, CENTER: tl.constexpr, BLOCK: tl.constexpr):
    step = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    for row in range(tl.program_id(0), M, step):
        x = tl.load(x_ptr + row * stride_xr + cols * stride_xc, mask=mask, other=0.0).to(tl.float32)
        if CENTER:                                              # LayerNorm: prvo ukloni srednju vrednost
            mean = tl.sum(x, axis=0) / N                        # deli se sa N, ne sa BLOCK
            x = tl.where(mask, x - mean, 0.0)                   # rep mora OPET na 0: inače ulazi (0 - mean)²
        ms = tl.sum(x * x, axis=0) / N
        y = x * tl.rsqrt(ms + eps)
        tl.store(y_ptr + row * stride_yr + cols, y, mask=mask)


def _norm(x, eps, center, num_programs=None, num_warps=8):
    if x.ndim != 2:
        raise ValueError("očekujem 2D tenzor")
    M, N = x.shape
    if N > MAX_BLOCK:
        raise ValueError(f"N={N} > {MAX_BLOCK}")
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    if M and N:
        norm_kernel[(min(M, num_programs or 320),)](x, y, x.stride(0), x.stride(1), N, M, N, eps, CENTER=center,
                                                    BLOCK=triton.next_power_of_2(N), num_warps=num_warps)
    return y


def layer_norm(x, eps=1e-5, **kw):
    return _norm(x, eps, True, **kw)


def rms_norm(x, eps=1e-6, **kw):
    return _norm(x, eps, False, **kw)


def layer_norm_naive(x, eps=1e-5):
    """Operacija po operacija (za brojanje kernela i poređenje)."""
    m = x.mean(-1, keepdim=True)
    c = x - m
    v = (c * c).mean(-1, keepdim=True)
    return c / torch.sqrt(v + eps)
