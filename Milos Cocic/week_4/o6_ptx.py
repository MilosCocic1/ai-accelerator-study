"""Oblast 6: fused (ceo red u registrima) naspram online softmax-a za sm_75, bez GPU-a. Pokretati sa env -u TRITON_INTERPRET."""
import warnings; warnings.filterwarnings("ignore")
import triton
from o3_ptx_softmax import info
from softmax_triton import softmax_kernel, softmax_online_kernel
print("triton", triton.__version__)
for ime, k, Bs in (("fused", softmax_kernel, (4096, 32768, 65536)), ("online", softmax_online_kernel, (1024, 4096, 8192))):
    for B in Bs:
        try: d, _ = info(k, "fp32", B, 8); print(f"{ime:6s} BLOCK={B:6d}  registri {d['regs']:3d}  spill {d['spill']:5d} B  ld {d['ld']:3d}  st {d['st']:3d}  shfl {d['shfl']}")
        except Exception as e: print(f"{ime:6s} BLOCK={B:6d}  ne kompajlira se: {type(e).__name__}: {str(e)[:120]}")
