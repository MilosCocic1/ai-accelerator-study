"""⚠️ T4, Oblast 5: numerička greška na pravom hardveru, poređenje sa CPU modelom (numerika.py).
Bez GPU-a se preskače."""
import torch

if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    from tiled_triton import matmul
    from numerika import matmul_bound, U32, U16
    torch.manual_seed(0)
    M = N = 256

    def stats(c, a, b, out_u):
        ref = a.double() @ b.double()
        s = a.double().abs() @ b.double().abs()
        e = (c.double() - ref).abs()
        r = e / s
        lim = matmul_bound(s, ref.abs(), a.shape[1], out_u)
        return r.median().item(), r.max().item(), (e / lim).max().item()

    print("1) FP32: greška/(|A||B|) u jedinicama u_fp32 (median / max) i max greška/granica")
    print(f"{'K':>6} {'podaci':>10} | {'Triton 64x64':>26} | {'cuBLAS':>26}")
    for K in (64, 256, 1024, 4096, 16384):
        for dist in ("randn", "uniform>0"):
            g = (lambda *s: torch.randn(*s, device="cuda")) if dist == "randn" else (lambda *s: torch.rand(*s, device="cuda"))
            a, b = g(M, K), g(K, N)
            row = f"{K:>6} {dist:>10} |"
            for c in (matmul(a, b), torch.matmul(a, b)):
                med, mx, rb = stats(c, a, b, U32)
                row += f" {med/U32:6.2f} {mx/U32:7.2f}  g/gr {rb:5.3f} |"
            print(row)

    print("\n2) FP16 ulazi: akumulacija (izlaz FP32) naspram ukupno (izlaz FP16), max greška/(|A||B|)")
    for K in (64, 256, 1024, 2048):
        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b = torch.randn(K, N, device="cuda", dtype=torch.float16)
        c32 = matmul(a, b, out_dtype=torch.float32, upcast=True)   # isti kernel, izlaz bez zaokruživanja na FP16
        c16 = matmul(a, b, upcast=True)
        _, e_acc, _ = stats(c32, a, b, U32)
        _, e_tot, rb = stats(c16, a, b, U16)
        _, e_cub, rbc = stats(torch.matmul(a, b), a, b, U16)
        print(f"   K={K:>5}: akumulacija {e_acc:.1e} | ukupno Triton {e_tot:.1e} (g/gr {rb:.2f}) | cuBLAS {e_cub:.1e} (g/gr {rbc:.2f})")
