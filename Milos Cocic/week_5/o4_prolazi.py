"""Pitanje 4, provera: koliko ekvivalentnih prolaza kroz DRAM ima F.layer_norm za uzak i sirok red? (FP32, ulaz 256 MiB)"""
import torch
import torch.nn.functional as F
import bench

if not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno")
UK = 2**26                                                  # elemenata = 256 MiB, mnogo vise od L2 (4 MiB)
print("red (N)   KiB po redu   F.layer_norm ms  prolaza   F.rms_norm ms  prolaza   x*2 ms  prolaza")
with torch.no_grad():
    for N in (256, 576, 1024, 4096, 16384, 65536):
        x = torch.randn(UK // N, N, device="cuda")
        w = torch.ones(N, device="cuda")
        f = {"ln": lambda: F.layer_norm(x, (N,)), "rms": lambda: F.rms_norm(x, (N,), w, 1e-5), "mul": lambda: x * 2}
        t = {k: [] for k in f}
        with bench.NvsmiSampler() as s:
            for r in range(6):                              # naizmenicno, svaki drugi krug obrnutim redom
                for k in (list(f) if r % 2 == 0 else list(f)[::-1]):
                    t[k] += bench.time_events(f[k], n_rep=5, n_warmup=2)
        bajt = x.numel() * 4
        v = {k: bench.summarize(t[k])["median"] for k in f}
        pr = {k: v[k] * 1e-3 * 238e9 / bajt for k in f}
        print(f"{N:7d} {N * 4 / 1024:13.1f} {v['ln']:16.3f} {pr['ln']:8.2f} {v['rms']:15.3f} {pr['rms']:8.2f} {v['mul']:8.3f} {pr['mul']:8.2f}")
        print("         ", bench.state_line(s.summary()))
        del x
