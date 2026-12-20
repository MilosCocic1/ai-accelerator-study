"""Nedelja 4, Oblast 5: tri racuna varijanse u FP32 (CPU). x = pomeraj + N(0,1), n = 1024, 200 redova."""
import numpy as np
from numerika import var_naive, var_two_pass, var_welford
rng = np.random.default_rng(0); z = rng.standard_normal((200, 1024))
print("pomeraj   naivno E[x²]-E[x]²      dva prolaza     Welford       (median relativne greske; u zagradi broj negativnih od 200)")
for p in (0, 10, 100, 1000, 10000):
    x = (z + p).astype(np.float32); r = x.astype(np.float64).var(-1); o = []
    for f in (var_naive, var_two_pass, var_welford):
        v = f(x); o.append(f"{np.median(np.abs(v - r) / r):.1e} ({(v < 0).sum():3d})")
    print(f"{p:7d}   {'     '.join(o)}")
