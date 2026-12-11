"""⚠️ T4, eksperiment sa JEDNOM promenom: zašto je Triton FP16 24x sporiji od cuBLAS-a?
Hipoteza (iz o3_ptx.py): na sm_75 Triton tl.dot za FP16 NE koristi tensor core (nema mma.sync), nego FMA.
Ako je tako: (1) FP16 Triton nikako ne može blizu cuBLAS FP16, (2) FP16 sa UPCAST-om u FP32 pre tl.dot
treba da bude ~brz kao FP32 Triton (isti FMA put, a FP16 ulaz = upola manje bajtova)."""
import torch

if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    import triton
    from tiled_triton import matmul
    from bench import cuda_timer, abba, report, state_line, NvsmiSampler, time_events, matmul_flops
    print("triton", triton.__version__, "| torch", torch.__version__)
    n = 2048; fl = matmul_flops(n, n, n)
    a16 = torch.randn(n, n, device="cuda", dtype=torch.float16); b16 = torch.randn(n, n, device="cuda", dtype=torch.float16)
    a32, b32 = a16.float(), b16.float()
    ref = a16.double() @ b16.double()
    v = {"FP16 tl.dot": lambda: matmul(a16, b16),
         "FP16 UPCAST->FP32 dot": lambda: matmul(a16, b16, upcast=True),
         "FP32 tl.dot": lambda: matmul(a32, b32)}
    for k, f in v.items():                                     # ispravnost pre brzine
        err = ((f().double() - ref).abs() / (a16.double().abs() @ b16.double().abs())).max().item()
        time_events(f, n_rep=3, n_warmup=10)
        print(f"{k:24s} max|err|/(|A||B|) = {err:.1e}")
    base = "FP16 tl.dot"
    for other in ("FP16 UPCAST->FP32 dot", "FP32 tl.dot"):
        with NvsmiSampler() as smp:
            r = abba(cuda_timer(v[base], inner=3), cuda_timer(v[other], inner=3), rounds=6)
        print(f"\nA = {base}  |  B = {other}")
        print(report(base, r["raw"]["A"], fl)); print(report(other, r["raw"]["B"], fl))
        print(f"odnos B/A: median {r['ratio_B_over_A']['median']:.2f}"); print(state_line(smp.summary()))
