"""Oblast 3: softmax kernel za sm_75 bez GPU-a: instrukcije, registri, spill, shared."""
import os, re, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from softmax_triton import softmax_kernel
def info(fn, dt, B, w, cc=75):
    sig = {"x_ptr": f"*{dt}", "y_ptr": f"*{dt}", **{k: "i32" for k in ("stride_xr", "stride_xc", "stride_yr", "M", "N")}, "BLOCK": "constexpr"}
    k = triton.compile(ASTSource(fn=fn, signature=sig, constexprs={(7,): B}), target=GPUTarget("cuda", cc, 32), options={"num_warps": w})
    ptx = k.asm["ptx"]
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f: f.write(ptx)
    o = subprocess.run([os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas"), "-v", f"-arch=sm_{cc}", f.name, "-o", os.devnull], capture_output=True, text=True).stderr
    os.unlink(f.name); g = lambda p: int(m.group(1)) if (m := re.search(p, o)) else 0
    c = lambda p: len(re.findall(p, ptx))
    return dict(regs=g(r"Used (\d+) reg"), spill=g(r"(\d+) bytes spill st"), shared_B=k.metadata.shared, barijera=c(r"bar\.sync|barrier\.sync"),
                ld=c(r"\bld\.global"), st=c(r"\bst\.global"), shfl=c(r"\bshfl")), ptx
if __name__ == "__main__":
    print("triton", triton.__version__)
    for dt, B, w in [("fp32", 1024, 4), ("fp32", 1024, 8), ("fp32", 4096, 4), ("fp32", 4096, 8), ("fp16", 4096, 8), ("fp32", 32768, 8)]:
        d, ptx = info(softmax_kernel, dt, B, w); print(f"{dt} BLOCK={B:5d} warps={w} el/niti={B//(32*w):4d}", d)
