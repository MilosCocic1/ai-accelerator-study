import numpy as np
from numerika import dot_sequential, dot_blocked, dot_splitk, rel_err, U32, U16
rng = np.random.default_rng(0)
n = 2000                                     # broj nezavisnih skalarnih proizvoda (elemenata C)

print("1) FP32 akumulacija, sekvencijalni lanac (kao Triton FMA put). greška/(|a||b|) u jedinicama u_fp32")
print(f"{'K':>6} | {'randn (srednja 0)':>22} | {'uniform [0,1) (sve > 0)':>25} | worst-case K·u | ~√K")
for K in (64, 256, 1024, 4096, 16384):
    row = f"{K:>6} |"
    for gen in (lambda: rng.standard_normal((n, K)), lambda: rng.random((n, K))):
        a, b = gen().astype(np.float32), gen().astype(np.float32)
        e = rel_err(dot_sequential(a, b), a, b) / U32
        row += f"  med {np.median(e):6.2f}  max {e.max():6.2f}  |"
    print(row, f"{K:>8}       {np.sqrt(K):6.1f}")

print("\n2) isti posao, drugi redosled (K = 4096, uniform > 0): greška/(|a||b|) u u_fp32")
K = 4096
a, b = rng.random((n, K)).astype(np.float32), rng.random((n, K)).astype(np.float32)
for name, f in (("sekvencijalno (lanac 4096)", dot_sequential),
                ("blokovano BK=32 (lanci 32 + 128)", lambda a, b: dot_blocked(a, b, 32)),
                ("split-K S=4 (lanci 1024 + 4)", lambda a, b: dot_splitk(a, b, 4)),
                ("np.sum (pairwise)", lambda a, b: (a * b).sum(1, dtype=np.float32))):
    e = rel_err(f(a, b), a, b) / U32
    print(f"   {name:34s} med {np.median(e):6.2f}  max {e.max():6.2f}")

print("\n3) FP16 ulazi: odakle dolazi greška? (randn, odnos prema |a||b|)")
print(f"{'K':>6} | {'akumulacija FP32':>17} | {'zaokruž. izlaza na FP16':>24} | {'ukupno':>8} | {'akumulator FP16 (bug)':>22}")
for K in (64, 256, 1024, 2048):
    a = rng.standard_normal((n, K)).astype(np.float16); b = rng.standard_normal((n, K)).astype(np.float16)
    c32 = dot_sequential(a, b)                        # FP32 akumulator, kao kernel
    c16 = c32.astype(np.float16)                      # upis izlaza u FP16
    e_acc, e_tot = rel_err(c32, a, b).max(), rel_err(c16, a, b).max()
    ref = (a.astype(np.float64) * b).sum(1); scale = (np.abs(a.astype(np.float64)) * np.abs(b)).sum(1)
    e_out = (np.abs(c16.astype(np.float64) - c32) / scale).max()
    e_bug = rel_err(dot_sequential(a, b, np.float16), a, b).max()
    print(f"{K:>6} | {e_acc:>17.1e} | {e_out:>24.1e} | {e_tot:>8.1e} | {e_bug:>22.1e}")
