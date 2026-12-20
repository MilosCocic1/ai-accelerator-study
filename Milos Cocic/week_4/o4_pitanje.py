"""Nedelja 4, Pitanje 4: GELU za negativne x, 1 + erf naspram erfc (FP32)."""
import math, torch
x = torch.tensor([-1., -3., -5., -6., -8.]); X = x.double(); r2 = math.sqrt(2)
ref = X * .5 * torch.erfc(-X / r2)
A = {"1 + erf": x * .5 * (1 + torch.erf(x / r2)), "erfc": x * .5 * torch.erfc(-x / r2), "F.gelu": torch.nn.functional.gelu(x)}
print("1+erf(-6/√2) u FP32 =", (1 + torch.erf(torch.tensor(-6.) / r2)).item())
for i in range(len(x)):
    print(f"x={x[i]:.0f} tacno {ref[i]:.3e} | " + " | ".join(f"{n} {v[i]:.3e} (rel {abs(v[i].double()-ref[i])/abs(ref[i]):.1e}, aps {abs(v[i].double()-ref[i]):.0e})" for n, v in A.items()))
p = torch.softmax(torch.tensor([0., -110.]), 0); print("log(softmax):", torch.log(p).tolist(), " log_softmax:", torch.log_softmax(torch.tensor([0., -110.]), 0).tolist())
