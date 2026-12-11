"""⚠️ T4: prvi Triton tiled matmul na GPU-u. Redosled: ispravnost -> prvi poziv (JIT) -> brzina (ABBA).
Bez GPU-a se preskače."""
import time
import torch

if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    from tiled_triton import matmul
    from bench import nvsmi, cuda_timer, abba, report, state_line, NvsmiSampler, time_events, matmul_flops, peak_fp32_tflops

    dev = "cuda"
    print(torch.cuda.get_device_name(), "| CC", torch.cuda.get_device_capability(), "| stanje:", nvsmi())

    # --- 1) ispravnost prema FP64 referenci (prava tolerancija tek u Oblasti 5) ---
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16):
        for (M, N, K) in [(64, 64, 64), (1000, 1000, 1000), (1, 4096, 257), (333, 77, 1025), (2048, 2048, 2048)]:
            a = torch.randn(M, K, device=dev, dtype=dtype)
            b = torch.randn(K, N, device=dev, dtype=dtype)
            c = matmul(a, b).double()
            ref = a.double() @ b.double()
            scale = (a.double().abs() @ b.double().abs())          # |A|@|B|: prirodna skala greške
            rel = ((c - ref).abs() / scale).max().item()
            cublas = ((torch.matmul(a, b).double() - ref).abs() / scale).max().item()
            print(f"{str(dtype):14s} M={M:>4} N={N:>4} K={K:>4}: max|err|/(|A||B|) Triton {rel:.1e}  cuBLAS {cublas:.1e}")

    # --- 2) prvi poziv za novu specijalizaciju = JIT kompilacija ---
    a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    b = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    matmul(a, b, BLOCK_M=128, BLOCK_N=64, BLOCK_K=32)   # nova kombinacija constexpr-a -> kompajlira se
    torch.cuda.synchronize(); print(f"\nprvi poziv (JIT) 128x64x32: {(time.perf_counter()-t0)*1e3:.0f} ms")

    # --- 3) brzina: Triton 64x64x32 naspram cuBLAS-a, naizmenično (ABBA) ---
    n = 2048
    for dtype in (torch.float16, torch.float32):
        a = torch.randn(n, n, device=dev, dtype=dtype); b = torch.randn(n, n, device=dev, dtype=dtype)
        f_tri = lambda: matmul(a, b, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32)
        f_cub = lambda: torch.matmul(a, b)
        for f in (f_tri, f_cub):
            time_events(f, n_rep=3, n_warmup=10)                  # warmup obe varijante
        with NvsmiSampler() as smp:
            r = abba(cuda_timer(f_cub, inner=5), cuda_timer(f_tri, inner=5), rounds=8)   # A = cuBLAS, B = Triton
        st = smp.summary()
        fl = matmul_flops(n, n, n)
        print(f"\n{dtype}  n={n}")
        print(report("cuBLAS (A)", r["raw"]["A"], fl))
        print(report("Triton 64x64x32 (B)", r["raw"]["B"], fl))
        print(state_line(st))
        rt = r["ratio_B_over_A"]
        print(f"odnos Triton/cuBLAS: median {rt['median']:.2f} (p10 {rt['p10']:.2f} / p90 {rt['p90']:.2f})")
        if dtype == torch.float32 and st:
            mhz = st["sm_mhz"][1]                                   # median takta TOKOM merenja
            pk = peak_fp32_tflops(mhz)
            for name, t in (("cuBLAS", r["A"]["median"]), ("Triton", r["B"]["median"])):
                print(f"  {name}: {fl/(t*1e-3)/1e12:.2f} TF = {fl/(t*1e-3)/1e12/pk:.0%} FP32 vrha na {mhz:.0f} MHz ({pk:.2f} TF)")
