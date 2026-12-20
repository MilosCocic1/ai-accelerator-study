"""Kako tl.sum / tl.max izgledaju posle kompajliranja za T4 (sm_75). Ne treba GPU. Pokretati BEZ TRITON_INTERPRET."""
import os, re, subprocess, tempfile, warnings
warnings.filterwarnings("ignore")
import triton, triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

@triton.jit
def ksum(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0); off = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + pid, tl.sum(tl.load(x_ptr + off, mask=off < N, other=0.0), axis=0))

def info(fn, sig, const, warps, cc=75):
    names = list(sig)
    k = triton.compile(ASTSource(fn=fn, signature=sig, constexprs={(names.index(n),): v for n, v in const.items()}),
                       target=GPUTarget("cuda", cc, 32), options={"num_warps": warps})
    ptx = k.asm["ptx"]
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f: f.write(ptx)
    o = subprocess.run([os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas"), "-v",
                        f"-arch=sm_{cc}", f.name, "-o", os.devnull], capture_output=True, text=True).stderr
    os.unlink(f.name)
    c = lambda p: len(re.findall(p, ptx))
    return dict(shfl=c(r"\bshfl"), add=c(r"\badd(\.rn)?\.f32"), st_shared=c(r"\bst\.shared"), ld_shared=c(r"\bld\.shared"),
                bar=c(r"\bbar\.sync|\bbarrier\.sync"), shared_B=k.metadata.shared, regs=int(re.search(r"Used (\d+)", o).group(1)))

if __name__ == "__main__":
    sig = {"x_ptr": "*fp32", "out_ptr": "*fp32", "N": "i32", "BLOCK": "constexpr"}
    for B, w in [(1024, 1), (1024, 2), (1024, 4), (1024, 8), (4096, 4)]:
        print(f"BLOCK={B:5d} warps={w}: el/niti={B//(32*w):3d}", info(ksum, sig, {"BLOCK": B}, w))
