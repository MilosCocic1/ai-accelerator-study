"""⚠️ T4, Oblast 3: ispravnost na GPU-u i koliko kernela svaka varijanta pokrece. NAMERNO bez vremena (prvo predvidjanje)."""
import torch
if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    import triton
    from collections import Counter
    from numerika import U32, softmax_bound, softmax_ref64
    from softmax_triton import softmax, softmax_naive
    from trace_map import load_events, is_kernel, profile_callable
    print("torch", torch.__version__, "triton", triton.__version__, torch.cuda.get_device_name())
    x = torch.randn(1024, 1000, device="cuda")
    comp = torch.compile(softmax_naive)
    V = {"naivna, eager": lambda: softmax_naive(x), "naivna, torch.compile": lambda: comp(x),
         "torch.softmax": lambda: torch.softmax(x, -1), "Triton fused": lambda: softmax(x)}
    xn = x.double().cpu().numpy(); r = softmax_ref64(xn); b = softmax_bound(xn)
    for ime, f in V.items():
        d = abs(f().double().cpu().numpy() - r)
        steps = 5; path = f"/tmp/trace_{len(ime)}.json"
        profile_callable(f, steps=steps, trace_path=path)
        c = Counter(e.name[:90] for e in load_events(path) if is_kernel(e))
        print(f"\n{ime}: max greška/granica {(d / b).max():.3f}, median {float(__import__('numpy').median(d / r)) / U32:.2f} u, "
              f"kernela po pozivu {sum(c.values()) / steps:g}")
        for k, n in c.items(): print(f"   {n / steps:g}x {k}")
