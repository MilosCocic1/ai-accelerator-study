"""Mutaciono testiranje softmax kernela (CPU interpreter). Prvo NOMINALNI kernel: ako on ne prolazi, rezultat ne važi."""
import os, pathlib, shutil, subprocess, sys, tempfile
src = pathlib.Path("softmax_triton.py").read_text()
GL, ONLINE = src.split("@triton.jit\ndef softmax_online_kernel", 1)          # mutira se samo fused kernel
ONLINE = "@triton.jit\ndef softmax_online_kernel" + ONLINE
M = {"rep = 0 umesto -inf": ('other=-float("inf")', "other=0.0"),
     "load bez maske": (', mask=mask, other=-float("inf"))', ")"),
     "store bez maske": ("+ cols, y, mask=mask)", "+ cols, y)"),
     "bez oduzimanja max-a": ("tl.exp(x - tl.max(x, axis=0))", "tl.exp(x)"),
     # sam "x = x.to(element_ty)" je EKVIVALENTAN mutant: tl.max(fp16) vraca fp32, pa je sve posle toga opet fp32
     "exp i suma u FP16": ("e = tl.exp(x - tl.max(x, axis=0))", "e = tl.exp(x - tl.max(x, axis=0)).to(x_ptr.dtype.element_ty)"),
     "preskoceni redovi": ("for row in range(tl.program_id(0), M, step)", "for row in range(tl.program_id(0), M - step, step)"),
     "stride kolone = 1": ("cols * stride_xc", "cols"),
     "akumulacija u BF16": ("y = e / tl.sum(e, axis=0)", "y = e / tl.sum(e.to(tl.bfloat16), axis=0).to(tl.float32)")}
def run(code):
    d = pathlib.Path(tempfile.mkdtemp()); (d / "softmax_triton.py").write_text(code)
    for f in ("test_softmax.py", "numerika.py"): shutil.copy(f, d)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "test_softmax.py"], cwd=d, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})      # mutanti uvek na CPU-u: upis van granica na GPU-u moze tiho da prodje
    return r.returncode, ([l for l in r.stdout.splitlines() if "passed" in l or "failed" in l or "error" in l] or [r.stdout[-150:]])[-1]
rc, msg = run(src); print(f"{'NOMINALNI':24s} -> {msg}")
if rc: sys.exit("nominalni kernel ne prolazi: mutanti ne znače ništa")
for ime, (a, b) in M.items():
    assert GL.count(a) == 1, ime
    rc, msg = run(GL.replace(a, b) + ONLINE)
    print(f"{ime:24s} -> {'UHVACENO' if rc == 1 or rc < 0 else 'PROSLO' if rc == 0 else 'NEVAZECE'}: {msg if rc >= 0 else 'proces pao'}")
