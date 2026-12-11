"""Mutaciono testiranje: namerno ubaci grešku u kernel i proveri da li je test_tiled.py hvata."""
import subprocess, sys, shutil, os, pathlib
src = pathlib.Path("tiled_triton.py").read_text()
mutants = {
    "bez K-maske na A": ("& (offs_k[None, :] < k_left), other=0.0)", ", other=0.0)"),
    "bez maske u store": ("tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))", "tl.store(c_ptrs, c)"),
    "akumulator FP16": ("acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)", "acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=a_ptr.dtype.element_ty)"),
    "poslednja grupa bez min()": ("group_size_m = min(num_pid_m - first_pid_m, GROUP_M)", "group_size_m = GROUP_M"),
    "stride_ak umesto stride_bk": ("b_ptrs += BLOCK_K * stride_bk", "b_ptrs += BLOCK_K * stride_ak"),
}
for name, (old, new) in mutants.items():
    assert old in src, name
    d = pathlib.Path(f"/tmp/mut/{name.replace(' ', '_')}"); d.mkdir(parents=True, exist_ok=True)
    (d / "tiled_triton.py").write_text(src.replace(old, new))
    for f in ("test_tiled.py", "numerika.py"):
        shutil.copy(f, d)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_tiled.py"],
                       cwd=d, capture_output=True, text=True, timeout=900)
    last = [l for l in r.stdout.splitlines() if "passed" in l or "failed" in l or "error" in l.lower()][-1:]
    if r.returncode < 0:                # proces ubijen signalom (npr. upis van bafera -> abort): uhvaćeno
        print(f"{name:28s} -> UHVAĆENO: proces pao (signal {-r.returncode})"); continue
    if r.returncode not in (0, 1):      # 2+ = pytest nije ni pokrenuo testove (import greška): to NIJE "uhvaćeno"
        print(f"{name:28s} -> NEVAŽEĆE (pytest kod {r.returncode}): {r.stdout[-300:]}"); continue
    print(f"{name:28s} -> {'UHVAĆENO' if r.returncode else 'PROŠLO NEOPAŽENO'}: {last[0] if last else r.stdout[-200:]}")
