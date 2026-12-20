"""Mutaciono testiranje online softmax-a (CPU interpreter). Prvo NOMINALNI kernel."""
import os, pathlib, shutil, subprocess, sys, tempfile
src = pathlib.Path("softmax_triton.py").read_text()
M = {"staro stanje se ne skalira": ("s = s * tl.exp(m - mn) + ts", "s = s + ts"),
     "novi tile se ne skalira": ("ts * tl.exp(tm - mn)", "ts"),
     "max tile-a nije konacan": ("tm = tl.maximum(tl.max(x, axis=0), LOW)", "tm = tl.max(x, axis=0)"),
     "max samo poslednjeg tile-a": ("mn = tl.maximum(m, tm)", "mn = tm"),
     "poslednji tile izostavljen": ("""for c0 in range(0, N, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            x = tl.load(xr + cols * stride_xc, mask=cols < N, other=-float("inf")).to(tl.float32)
            tm""", """for c0 in range(0, N - BLOCK + 1, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            x = tl.load(xr + cols * stride_xc, mask=cols < N, other=-float("inf")).to(tl.float32)
            tm"""),
     "rep = 0": ("""other=-float("inf")).to(tl.float32)
            tm""", """other=0.0).to(tl.float32)
            tm""")}
def run(code):
    d = pathlib.Path(tempfile.mkdtemp()); (d / "softmax_triton.py").write_text(code)
    for f in ("test_online.py", "numerika.py"): shutil.copy(f, d)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "test_online.py"], cwd=d, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})      # mutanti uvek na CPU-u: upis van granica na GPU-u moze tiho da prodje
    return r.returncode, ([l for l in r.stdout.splitlines() if "passed" in l or "failed" in l or "error" in l] or [r.stdout[-150:]])[-1]
rc, msg = run(src); print(f"{'NOMINALNI':28s} -> {msg}")
if rc: sys.exit("nominalni kernel ne prolazi: mutanti ne znače ništa")
for ime, (a, b) in M.items():
    assert src.count(a) == 1, ime
    rc, msg = run(src.replace(a, b))
    print(f"{ime:28s} -> {'UHVACENO' if rc == 1 or rc < 0 else 'PROSLO' if rc == 0 else 'NEVAZECE'}: {msg if rc >= 0 else 'proces pao'}")
