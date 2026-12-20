"""Oblast 2: diff i put poziva na CPU-u. Bez GPU-a i bez mreze."""
import difflib, inspect, textwrap
import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import norma
from host_alat import Snimi, ime

red = lambda f, n: [x + "\n" for x in textwrap.dedent(inspect.getsource(f)).replace(f"def {f.__name__}", "def forward").rstrip().split("\n")]
print("1) diff\n" + "".join(difflib.unified_diff(red(norma.ORIGINAL, 0), red(norma.fused, 0), "original", "fused", n=0)))

print("2) sta dispatcher vidi na CPU-u")
for dt in (torch.float32, torch.float16):
    n, x = LlamaRMSNorm(576, 1e-5).to(dt), torch.randn(1, 1, 576, dtype=dt)
    for v in norma.VERZIJE:
        with norma.verzija(v), torch.no_grad(), Snimi() as s: n(x)
        print(f"   {str(dt)[6:]:8s}{v:9s}{len(s.niz)}: {' '.join(ime(f) for f, *_ in s.niz)}")

print("3) registrovani kerneli za _fused_rms_norm")
for k in ("CPU", "CUDA"):
    print(f"   {k:5s}{torch._C._dispatch_has_kernel_for_dispatch_key('aten::_fused_rms_norm', k)}")
print("prekidac na kraju:", norma.trenutna())
