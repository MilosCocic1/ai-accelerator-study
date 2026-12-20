"""Oblast 4, primer na CPU-u: cena omotaca oko operacije i zasto cProfile nije stoperica. Tenzor ima 1 element, pa je racunanje zanemarljivo."""
import cProfile, statistics, time
import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

torch.set_num_threads(1)
x, norm = torch.ones(1, 1, 1), LlamaRMSNorm(1)


def us(fn, n=3000, rundi=9):
    t = []
    for _ in range(rundi):
        a = time.perf_counter()
        for _ in range(n): fn()
        t.append((time.perf_counter() - a) / n * 1e6)
    return statistics.median(t)


with torch.no_grad():
    a, b, c, d = us(lambda: None), us(lambda: x * x), us(lambda: norm.forward(x)), us(lambda: norm(x))
    print(f"prazan Python poziv              {a:6.2f} us\njedno mnozenje                   {b:6.2f} us\n"
          f"RMSNorm.forward (6 operatora)    {c:6.2f} us\nRMSNorm preko nn.Module          {d:6.2f} us")
    p = cProfile.Profile(); p.enable(); e = us(lambda: norm(x)); p.disable()
    print(f"isto, dok radi cProfile          {e:6.2f} us   <- {e / d:.1f}x sporije: broji pozive tacno, vreme naduvava")
