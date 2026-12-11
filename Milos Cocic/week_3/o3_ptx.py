"""Kompajliraj Triton kernel za ciljni GPU BEZ GPU-a i proveri da li tl.dot ide na tensor core (mma) ili FMA."""
import re, sys, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from tiled_triton import matmul_kernel

def compile_for(cc, dtype, BM=64, BN=64, BK=32, warps=4, stages=2, upcast=False):
    sig = {"a_ptr": f"*{dtype}", "b_ptr": f"*{dtype}", "c_ptr": f"*{dtype}",
           "M": "i32", "N": "i32", "K": "i32",
           **{f"stride_{n}": "i32" for n in ("am", "ak", "bk", "bn", "cm", "cn")},
           "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr",
           "GROUP_M": "constexpr", "INPUT_PRECISION": "constexpr", "UPCAST": "constexpr"}
    const = {"BLOCK_M": BM, "BLOCK_N": BN, "BLOCK_K": BK, "GROUP_M": 8, "INPUT_PRECISION": "ieee", "UPCAST": upcast}
    src = ASTSource(fn=matmul_kernel, signature=sig, constexprs={(i,): v for i, (k, v) in
                    enumerate(sig.items()) if k in const for v in [const[k]]})
    return triton.compile(src, target=GPUTarget("cuda", cc, 32), options={"num_warps": warps, "num_stages": stages})


def ptxas_info(cc, dtype, *cfg, upcast=False):
    """Registri po niti i spill (ptxas -v, isti ptxas koji Triton koristi). Ne treba GPU."""
    import os, subprocess, tempfile
    k = compile_for(cc, dtype, *cfg, upcast=upcast)
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas")
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(k.asm["ptx"])
    out = subprocess.run([ptxas, "-v", f"-arch=sm_{cc}", f.name, "-o", os.devnull], capture_output=True, text=True).stderr
    os.unlink(f.name)
    g = lambda pat: int(m.group(1)) if (m := re.search(pat, out)) else 0
    return dict(regs=g(r"Used (\d+) registers"), spill_st=g(r"(\d+) bytes spill stores"),
                spill_ld=g(r"(\d+) bytes spill loads"), shared=k.metadata.shared)

if __name__ == "__main__":
  print("triton", triton.__version__)
  for cc in (75, 80):
    for dt in ("fp16", "fp32"):
        try:
            k = compile_for(cc, dt)
            ptx, ttgir = k.asm["ptx"], k.asm["ttgir"]
            mma = len(re.findall(r"\bmma\.sync", ptx)); fma = len(re.findall(r"\bfma\.rn\.f32", ptx))
            enc = sorted(set(re.findall(r"#ttg\.(\w+)<", ttgir)))
            print(f"sm_{cc} {dt}: mma.sync={mma:4d}  fma.rn.f32={fma:5d}  ttgir layouti={enc}")
            if cc == 75:
                for up in ((False, True) if dt == "fp16" else (False,)):
                    print(f"        ptxas{' UPCAST' if up else ''}:", ptxas_info(75, dt, 64, 64, 32, 4, 2, upcast=up))
        except Exception as e:
            print(f"sm_{cc} {dt}: GREŠKA {type(e).__name__}: {str(e)[:200]}")
