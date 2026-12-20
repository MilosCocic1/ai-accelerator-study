"""Oblast 5: sta kompajler uradi sa spojenom normom, i da li prekidac radi uz torch.compile? CPU; CUDA tenzori su lazni (samo oblik i tip)."""
import torch, torch.nn.functional as F
from torch._dynamo.testing import CompileCounterWithBackend
from torch._inductor.decomposition import select_decomp_table
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import norma

ime = lambda t: getattr(t, "__name__", str(t)).replace(".default", "").replace("aten.", "")
print("1) F.rms_norm na (laznom) CUDA tenzoru")
with FakeTensorMode(allow_non_fake_inputs=True), torch.no_grad():
    x, w = torch.empty(1, 1, 576, device="cuda"), torch.empty(576, device="cuda")
    for n, t in (("eager vidi", None), ("Inductor posle dekompozicije", select_decomp_table())):
        g = make_fx(lambda x, w: F.rms_norm(x, (576,), w, 1e-5), decomposition_table=t)(x, w)
        print(f"   {n:30s}", " ".join(str(k.target).replace("aten.", "") for k in g.graph.nodes if k.op == "call_function" and "getitem" not in str(k.target)))

print("\n2) jedna kompajlirana funkcija, pa promena prekidaca")
mod, x = LlamaRMSNorm(576, 1e-5), torch.randn(1, 4, 576)
def korak(x): return mod(x)
b = CompileCounterWithBackend("eager"); c = torch.compile(korak, backend=b)
with torch.no_grad():
    for v in ("original", "fused"):
        norma.postavi(v); c(x)
        ima = any("rms_norm" in str(k.target) for k in b.graphs[-1].graph.nodes)
        print(f"   prekidac = {v:9s} kompilacija do sada {len(b.graphs)}; poslednji graf sadrzi rms_norm: {ima}")
norma.postavi("original")
