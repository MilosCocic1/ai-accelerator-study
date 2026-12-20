"""⚠️ T4, Oblast 5: ispravnost i broj kernela za LayerNorm. Bez vremena (merenje ide u bloku na kraju, posle predvidjanja)."""
import torch
if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    import numpy as np, triton
    from collections import Counter
    from numerika import U32, norm_bound, norm_ref64
    from norm_triton import layer_norm, layer_norm_naive, rms_norm
    from trace_map import load_events, is_kernel, profile_callable
    print("torch", torch.__version__, "triton", triton.__version__, torch.cuda.get_device_name())
    F = torch.nn.functional; N = 1000; x = torch.randn(1024, N, device="cuda") + 0.5; xn = x.double().cpu().numpy()
    comp = torch.compile(layer_norm_naive)
    V = {"LN naivno, eager": (lambda: layer_norm_naive(x), True, 1e-5), "LN naivno, compile": (lambda: comp(x), True, 1e-5),
         "F.layer_norm": (lambda: F.layer_norm(x, (N,)), True, 1e-5), "LN Triton": (lambda: layer_norm(x), True, 1e-5),
         "F.rms_norm": (lambda: F.rms_norm(x, (N,), eps=1e-6), False, 1e-6), "RMS Triton": (lambda: rms_norm(x), False, 1e-6)}
    out = []
    for i, (ime, (f, c, eps)) in enumerate(V.items()):
        r, b = norm_ref64(xn, eps, c), norm_bound(xn, eps, c); d = np.abs(f().double().cpu().numpy() - r); p = f"/tmp/ln_{i}.json"
        profile_callable(f, steps=5, trace_path=p); k = Counter(e.name[:80] for e in load_events(p) if is_kernel(e))
        out.append(f"\n{ime}: max greška/granica {(d / b).max():.3f}, median {np.median(d / np.abs(r)) / U32:.2f} u, kernela po pozivu {sum(k.values()) / 5:g}\n" + "\n".join(f"   {n / 5:g}x {q}" for q, n in k.items()))
    print("\n".join(out))
