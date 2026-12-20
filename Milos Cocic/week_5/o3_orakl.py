"""Oblast 3, primer: testiranje orakla. Ubaci poznatu gresku, pa vidi koja mera je vidi."""
import torch
from metrike_t import mere

g = torch.Generator().manual_seed(0)
r = torch.randn(256, 576, generator=g, dtype=torch.float64)
def sve(f):
    x = r.clone(); return f(x)
def token(x): x[100] = x[101]; return x
def kanal(x): x[:, 7] = 0; return x
slucajevi = [("sum zaokruzivanja FP32", sve(lambda x: x.float().double())),
             ("sve x 1,05", sve(lambda x: x * 1.05)),
             ("sve + 0,05", sve(lambda x: x + 0.05)),
             ("jedan token pogresan", sve(token)),
             ("jedan kanal = 0", sve(kanal))]
print(f"{'greska':24s}{'max|d|':>9s}{'rel':>9s}{'najg.token':>12s}{'1-cos':>9s}{'1-PCC':>9s}")
for ime, x in slucajevi:
    m = mere(x, r)
    print(f"{ime:24s}{m['max_abs']:9.1e}{m['rel']:9.1e}{m['rel_token']:12.1e}{abs(1 - m['cos']):9.1e}{abs(1 - m['pcc']):9.1e}")
