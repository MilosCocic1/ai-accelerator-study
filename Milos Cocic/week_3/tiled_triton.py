"""Nedelja 3, Oblast 3: tiled matmul u Tritonu (C = A @ B).

Na GPU-u: pravi kernel. Bez GPU-a: Triton interpreter (TRITON_INTERPRET=1 PRE importa triton-a)
izvršava isti kernel na CPU-u sa NumPy-jem; sporo, ali dovoljno za proveru ispravnosti.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,          # strides u ELEMENTIMA (kao torch .stride(), Nedelja 1)
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,   # "ieee" = pravi FP32 (T4 ionako nema TF32)
    UPCAST: tl.constexpr = False,    # eksperiment: FP16 ulaz -> FP32 pre tl.dot
):
    # 1) koji izlazni tile računa ovaj program (CTA)? grouped ordering radi L2 reuse-a
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)        # poslednja grupa može biti kraća
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 2) indeksi redova/kolona tile-a i pokazivači: offset = i*stride0 + j*stride1 (Nedelja 1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak   # (BLOCK_M, BLOCK_K)
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn   # (BLOCK_K, BLOCK_N)

    # 3) mainloop po K: akumulator u FP32 bez obzira na dtype ulaza
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        if UPCAST:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)  # na GPU-u: tensor core (FP16) ili FMA (FP32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 4) upis: maska da ivični tile ne piše van C
    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def matmul(a: torch.Tensor, b: torch.Tensor, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8,
           num_warps=4, num_stages=2, out_dtype=None, input_precision="ieee", upcast=False) -> torch.Tensor:
    """Wrapper. Ne traži contiguous ulaze: strides idu u kernel."""
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0], "unutrašnje dimenzije se ne slažu"
    assert a.device == b.device and a.dtype == b.dtype
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=out_dtype or a.dtype)
    if M == 0 or N == 0:                     # prazan izlaz: grid bi bio 0, nema šta da se pokrene
        return c
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    kw = dict(BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M, INPUT_PRECISION=input_precision, UPCAST=upcast)
    if a.is_cuda:
        kw.update(num_warps=num_warps, num_stages=num_stages)
    matmul_kernel[grid](a, b, c, M, N, K,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                        **kw)
    return c


def pid_to_tile(pid, M, N, BLOCK_M, BLOCK_N, GROUP_M):
    """Ista grouped-ordering logika kao u kernelu, u čistom Python-u (za testove i crtanje)."""
    num_pid_m = -(-M // BLOCK_M)
    num_pid_n = -(-N // BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    return first_pid_m + ((pid % num_pid_in_group) % group_size_m), (pid % num_pid_in_group) // group_size_m
