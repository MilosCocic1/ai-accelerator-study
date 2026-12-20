"""Pitanje 6: zasto NaN prodje kroz kauzalnu masku (4 tokena, NaN u tokenu 2)."""
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
S, n = 4, 2
zabranjeno = torch.ones(S, S, dtype=torch.bool).triu(1)


def attention(q, k, v, skor_prvo_maska=True):
    s = (q @ k.T / math.sqrt(q.shape[1])).masked_fill(zabranjeno, -math.inf)
    w = torch.softmax(s, -1)
    return w, w @ v


q, k, v = (torch.randn(S, 8) for _ in range(3))
print("0 * NaN =", 0.0 * float("nan"), "| 0 * 1e30 =", 0.0 * 1e30)
for ime, los in (("konacna, ali ogromna vrednost 1e30", 1e30), ("NaN", float("nan"))):
    vv = v.clone(); vv[n] = los
    w, y = attention(q, k, vv)
    print(f"\n{ime} u v[{n}]: tezine tokena 0 = {[round(a, 2) for a in w[0].tolist()]}")
    print("  tokeni sa promenjenim izlazom:", [i for i in range(S) if not torch.equal(y[i], attention(q, k, v)[1][i])])
for uredjaj in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
    Q, K, V = (torch.randn(1, 9, 32, 64, device=uredjaj) for _ in range(3))
    V[:, :, 20] = float("nan")
    y = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    print(f"\nPyTorch SDPA, {uredjaj}, NaN samo u v tokena 20 -> NaN na izlazu: {y.isnan().any(-1).any(1)[0].nonzero().flatten().tolist()}")
