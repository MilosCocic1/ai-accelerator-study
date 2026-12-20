"""Oblast 4: u koje PTX instrukcije idu nelinearne funkcije na sm_75. Ne treba GPU; pokretati sa env -u TRITON_INTERPRET."""
import re, warnings
warnings.filterwarnings("ignore")
import triton, triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
@triton.jit
def k(x_ptr, y_ptr, OP: tl.constexpr):
    o = tl.arange(0, 32); x = tl.load(x_ptr + o)
    if OP == 0: y = tl.exp(x)
    elif OP == 1: y = tl.sqrt(x)
    elif OP == 2: y = tl.rsqrt(x)
    elif OP == 3: y = tl.sigmoid(x)
    else: y = tl.erf(x)
    tl.store(y_ptr + o, y)
print("triton", triton.__version__)
for i, ime in enumerate(("exp", "sqrt", "rsqrt", "sigmoid", "erf")):
    z = triton.compile(ASTSource(fn=k, signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "OP": "constexpr"}, constexprs={(2,): i}),
                       target=GPUTarget("cuda", 75, 32), options={"num_warps": 1})
    p = z.asm["ptx"]; ops = re.findall(r"^\s*((?:mul|add|sub|fma|ex2|sqrt|rsqrt|div|abs|neg|selp|setp)\.[a-z0-9.]*f32)", p[p.find("ld.global"):], re.M)
    print(f"{ime:8s} {len(ops):2d} instr: {', '.join(ops)}")
