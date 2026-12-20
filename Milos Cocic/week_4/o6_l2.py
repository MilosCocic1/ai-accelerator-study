"""⚠️ T4: da li drugo citanje reda u online softmax-u dolazi iz kesa?
Ukupna velicina je uvek 64 MiB, menja se samo sirina reda. Predvidjanje hipoteze: uski redovi ~2 ekv. prolaza (drugo citanje iz kesa),
siroki ~3 (red istisnut iz kesa pre drugog citanja)."""
import torch
from o6_mere import par
if not torch.cuda.is_available():
    print("⚠️ nema CUDA uređaja: T4 ćelija preskočena")
else:
    from softmax_triton import softmax, softmax_online
    for N in (1024, 2048, 4096, 8192, 16384):
        x = torch.randn(2 ** 24 // N, N, device="cuda")
        par(f"N = {N}, red {N * 4 // 1024} KiB", x, ("online", lambda: softmax_online(x, block=1024), None), ("fused", lambda: softmax(x), 2), rounds=4)
        del x; torch.cuda.empty_cache()
