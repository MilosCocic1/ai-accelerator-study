"""Mutaciono testiranje normalizacije (CPU interpreter). Prvo NOMINALNI kernel."""
import os, pathlib, shutil, subprocess, sys, tempfile
src = pathlib.Path("norm_triton.py").read_text()
M = {"rep nije vracen na 0": ("x = tl.where(mask, x - mean, 0.0)", "x = x - mean"),
     "deljenje sa BLOCK (mean)": ("tl.sum(x, axis=0) / N ", "tl.sum(x, axis=0) / BLOCK "),
     "deljenje sa BLOCK (var)": ("tl.sum(x * x, axis=0) / N", "tl.sum(x * x, axis=0) / BLOCK"),
     "racun u FP16": ("other=0.0).to(tl.float32)", "other=0.0)"),
     "bez eps": ("tl.rsqrt(ms + eps)", "tl.rsqrt(ms)"),
     "eps van korena": ("x * tl.rsqrt(ms + eps)", "x / (tl.sqrt(ms) + eps)"),
     "varijansa sa N-1": ("ms = tl.sum(x * x, axis=0) / N", "ms = tl.sum(x * x, axis=0) / (N - CENTER)"),
     "E[x2]-E[x]2": ("ms = tl.sum(x * x, axis=0) / N", "ms = tl.sum((x + mean) * (x + mean) * mask, axis=0) / N - mean * mean if CENTER else tl.sum(x * x, axis=0) / N"),
     "load bez maske": ("mask=mask, other=0.0)", "mask=None)")}
def run(code):
    d = pathlib.Path(tempfile.mkdtemp()); (d / "norm_triton.py").write_text(code)
    for f in ("test_norm.py", "numerika.py"): shutil.copy(f, d)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "test_norm.py"], cwd=d, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})      # mutanti uvek na CPU-u: upis van granica na GPU-u moze tiho da prodje
    return r.returncode, ([l for l in r.stdout.splitlines() if "passed" in l or "failed" in l or "error" in l] or [r.stdout[-150:]])[-1]
rc, msg = run(src); print(f"{'NOMINALNI':26s} -> {msg}")
if rc: sys.exit("nominalni kernel ne prolazi: mutanti ne znače ništa")
for ime, (a, b) in M.items():
    assert src.count(a) == 1, ime
    rc, msg = run(src.replace(a, b))
    print(f"{ime:26s} -> {'UHVACENO' if rc == 1 or rc < 0 else 'PROSLO' if rc == 0 else 'NEVAZECE'}: {msg if rc >= 0 else 'proces pao'}")
