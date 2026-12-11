import os; os.environ["TRITON_INTERPRET"] = "1"        # PRE importa triton-a
import torch, numpy as np
from tiled_triton import matmul, pid_to_tile

torch.manual_seed(0)
print("Triton interpreter (CPU), poređenje sa FP64 referencom:")
for (M, N, K) in [(64, 64, 64), (100, 37, 70), (1, 129, 33), (130, 1, 7), (65, 65, 1)]:
    a = torch.randn(M, K); b = torch.randn(K, N)
    c = matmul(a, b, BLOCK_M=32, BLOCK_N=32, BLOCK_K=16)
    ref = a.double() @ b.double()
    print(f"  M={M:>3} N={N:>3} K={K:>3}: max|err| = {(c.double()-ref).abs().max():.1e}")

# nekontinualni ulaz: B kao view transponovanog tenzora, bez .contiguous()
a = torch.randn(48, 40); bt = torch.randn(24, 40); b = bt.T
print("  B = bt.T, strides", b.stride(), "contiguous:", b.is_contiguous(),
      "-> max|err| =", f"{(matmul(a, b, 16, 16, 16).double() - a.double() @ b.double()).abs().max():.1e}")

# grouped ordering: redosled kojim programi pokrivaju C (M=N=8 tile-ova, GROUP_M=2 i =1)
for G in (1, 2):
    grid = np.zeros((4, 6), int)
    for pid in range(24):
        pm, pn = pid_to_tile(pid, 4*32, 6*32, 32, 32, G); grid[pm, pn] = pid
    print(f"\nGROUP_M={G}: pid koji računa tile C[pid_m, pid_n]\n", grid)
