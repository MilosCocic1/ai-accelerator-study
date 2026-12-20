"""Oblast 5: LayerNorm/RMSNorm za sm_75 bez GPU-a. Pokretati sa env -u TRITON_INTERPRET."""
import os, re, subprocess, tempfile, warnings
warnings.filterwarnings("ignore")
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from norm_triton import norm_kernel
print("triton", triton.__version__)
for ime, c in (("LayerNorm", True), ("RMSNorm", False)):
    for B in (1024, 4096):
        sig = {"x_ptr": "*fp32", "y_ptr": "*fp32", **{k: "i32" for k in ("stride_xr", "stride_xc", "stride_yr", "M", "N")}, "eps": "fp32", "CENTER": "constexpr", "BLOCK": "constexpr"}
        k = triton.compile(ASTSource(fn=norm_kernel, signature=sig, constexprs={(8,): c, (9,): B}), target=GPUTarget("cuda", 75, 32), options={"num_warps": 8})
        p = k.asm["ptx"]
        with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f: f.write(p)
        o = subprocess.run([os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas"), "-v", "-arch=sm_75", f.name, "-o", os.devnull], capture_output=True, text=True).stderr
        os.unlink(f.name); n = lambda q: len(re.findall(q, p))
        print(f"{ime:9s} BLOCK={B}: shfl={n(r'\bshfl')}, ld.global={n(r'ld.global')}, st.global={n(r'st.global')}, rsqrt={n('rsqrt.approx')}, {re.search(r'Used \d+ registers', o).group(0)}, spill {re.search(r'(\d+) bytes spill st', o).group(1)}")
