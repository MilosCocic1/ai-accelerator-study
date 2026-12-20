"""Oblast 3 (H2): isti CUDA Graph na razlicitim taktovima. Menja se samo takt jezgra; posao je identican.

  python o3_takt.py            T4 -> o3_takt.json, o3_trace_prefill.json
  python o3_takt.py --samo-roofline   T4 -> samo roofline po obliku, o3_roofline.json
  python o3_takt.py --proba    CPU: proverava KOD (takt je izmisljen)

Takt: prvo proba nvidia-smi -lgc (trazi root; na kraju se uvek vraca sa -rgc). Ako nije dozvoljeno: pauze izmedju poziva,
pa limit snage dozvoljava visi takt. Merilo se prvo BAZDARI: matmul 4096 (ocekivano blizu -1) i sabiranje 256 MB (ocekivano blizu 0).
"""
import json, statistics, subprocess, sys, time
import torch
import bench
from metrike_t import mere
from o2_alat import ucitaj_model, kopija, snimi
from roofline import krov, matmuli_iz_tracea, osetljivost

PROBA, SAMO = "--proba" in sys.argv, "--samo-roofline" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, RUNDI = ("cpu", 2) if PROBA else ("cuda", 3)
D = "referenca_proba" if PROBA else "../week_5/referenca"
TOL = dict(fp32=2e-5, fp16=3e-2)
TAKTOVI, PAUZE = (600, 750, 900, 1050), (0.0, 1.0, 4.0)                  # MHz; pauza u umnoscima trajanja


def smi(*a):
    try:
        return subprocess.run(["nvidia-smi", *a], capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        return None


def jednom(replay, ocek_ms):
    """Pusti graf; dok GPU radi, host cita takt. Vraca (ms, median takta) ili None ako uzorka nema."""
    if PROBA:
        return None
    s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize(); s.record(); replay(); e.record()
    f, t0 = [], time.perf_counter()
    while not e.query():
        if (time.perf_counter() - t0) * 1e3 > 0.2 * ocek_ms:            # preskoci pocetak
            q = bench.nvsmi()
            if q and not e.query(): f.append(q["sm_mhz"])
        time.sleep(0.002)
    return (s.elapsed_time(e), statistics.median(f)) if f else None


@torch.no_grad()
def main():
    u = torch.load(f"{D}/ulazi.pt", weights_only=True)["prozori"].to(DEV)
    n, v = (256, 2**18) if PROBA else (4096, 2**26)
    A, B_, v1, v2 = torch.randn(n, n, device=DEV), torch.randn(n, n, device=DEV), torch.randn(v, device=DEV), torch.randn(v, device=DEV)
    C, w = torch.empty_like(A), torch.empty_like(v1)
    posao = {"bazdarenje matmul 4096": (lambda: torch.mm(A, B_, out=C), None), "bazdarenje sabiranje": (lambda: torch.add(v1, v2, out=w), None)}
    m32, m16 = ucitaj_model("fp32", PROBA, DEV), ucitaj_model("fp16", PROBA, DEV)
    x4, x8, s1 = u[:4, :256].clone(), u[:8, :256].clone(), u[:1, 256:257].clone()
    kes = m32(input_ids=u[:1, :256].clone(), use_cache=True, logits_to_keep=1).cache
    posao["prefill fp32 B4"] = (lambda: m32(input_ids=x4, use_cache=True, logits_to_keep=1).logits, "fp32")
    posao["prefill fp16 B8"] = (lambda: m16(input_ids=x8, use_cache=True, logits_to_keep=1).logits, "fp16")
    posao["decode fp32 B1"] = (lambda: m32(input_ids=s1, cache=kopija(kes), use_cache=True).logits, "fp32")

    if SAMO: posao = {k: posao[k] for k in ("bazdarenje matmul 4096", "prefill fp32 B4")}
    graf = {}
    for ime, (fn, d) in posao.items():
        cilj = fn().clone()
        t1 = 1.0
        if not PROBA:                                                    # ponovi korak da jedan graf traje bar ~100 ms (citanje takta)
            r1, _ = snimi(fn, 1, PROBA); r1(); t1 = bench.time_events(r1, n_rep=3, n_warmup=1)[0]
        k = min(64, max(1, round(100 / t1))) if not PROBA else 1
        rep, z = snimi(fn, k, PROBA); rep()
        if d and not mere(z, cilj)["rel"] < TOL[d]:
            raise SystemExit(f"{ime}: CUDA Graph daje drugi rezultat; vreme se ne meri")
        graf[ime] = (rep, k, t1 * k)

    nac = "pauze"
    if not PROBA:
        r = smi("-lgc", f"{TAKTOVI[0]},{TAKTOVI[0]}")
        ok = r is not None and r.returncode == 0
        if ok:
            bench.time_events(graf["bazdarenje matmul 4096"][0], n_rep=3, n_warmup=2)
            p = jednom(*graf["bazdarenje matmul 4096"][::2]); ok = bool(p) and abs(p[1] - TAKTOVI[0]) < 40
            print(f"nvidia-smi -lgc: prihvaceno, trazeno {TAKTOVI[0]} MHz, izmereno {p[1] if p else 'n/a'}")
        else:
            print("nvidia-smi -lgc nije dozvoljeno:", (r.stdout + r.stderr).strip()[:120] if r else "nema nvidia-smi")
        nac = "lgc" if ok else "pauze"
        if not ok: smi("-rgc")
    print("takt menjam preko:", nac if not PROBA else "PROBA (izmisljen takt)")

    tacke = {k: [] for k in graf}
    try:
        for r in range(0 if SAMO else RUNDI):
            for nivo in (TAKTOVI if nac == "lgc" else PAUZE)[::1 if r % 2 == 0 else -1]:
                if nac == "lgc": smi("-lgc", f"{nivo},{nivo}")
                for ime, (rep, k, oc) in graf.items():
                    for i in range(8):
                        if nac == "pauze" and not PROBA: time.sleep(nivo * oc / 1e3)
                        p = jednom(rep, oc) if not PROBA else (100.0 / (1 + nivo / 10) + i, 1000.0 * (1 + nivo / 10))
                        if i >= 3 and p: tacke[ime].append((nivo, p[0] / k, p[1]))
    finally:
        if nac == "lgc": smi("-rgc")

    rez = dict(nacin=nac, tacke=tacke, osetljivost={})
    if not SAMO: print(f"\n{'':26s}{'takt MHz (median po nivou)':>34s}{'ms po koraku':>34s}{'osetljivost':>13s}")
    for ime, p in ({} if SAMO else tacke).items():
        niv = sorted({a for a, _, _ in p})
        f = [statistics.median(c for a, _, c in p if a == q) for q in niv]; t = [statistics.median(b for a, b, _ in p if a == q) for q in niv]
        try:
            o = f"{osetljivost([c for *_, c in p], [b for _, b, _ in p])[0]:.2f}"
        except ValueError as g:
            o = str(g)
        rez["osetljivost"][ime] = o
        print(f"{ime:26s}{' / '.join(f'{a:.0f}' for a in f):>34s}{' / '.join(f'{a:.3g}' for a in t):>34s}{o:>13s}")

    if not PROBA:
        import trace_map
        rep, _, oc = graf["prefill fp32 B4"]
        try:                                                             # takt se zakljuca i izmeri DOK graf radi; ranija verzija je uzorkovala i cuvanje trace-a
            if nac == "lgc": smi("-lgc", "900,900")
            mhz = statistics.median(jednom(rep, oc)[1] for _ in range(6))
            trace_map.profile_callable(posao["prefill fp32 B4"][0], steps=5, trace_path="o3_trace_prefill.json")
            posle = statistics.median(jednom(rep, oc)[1] for _ in range(3))
        finally:
            if nac == "lgc": smi("-rgc")
        print(f"takt pre / posle profilisanja: {mhz:.0f} / {posle:.0f} MHz")
        with open("o3_trace_prefill.json") as g:
            mm = matmuli_iz_tracea(json.load(g)["traceEvents"])
        print(f"\nroofline po obliku, prefill FP32 B4, takt {mhz:.0f} MHz (bez brojaca)")
        print(f"{'M x K x N':>20s}{'poziva':>8s}{'us':>9s}{'TFLOP/s':>9s}{'FLOP/B':>8s}{'compute plafon':>16s}{'% plafona':>11s}{'udeo matmul-a':>15s}")
        uk = sum(sum(q) for q in mm.values())
        for (M, K, N), q in sorted(mm.items(), key=lambda a: -sum(a[1])):
            t = statistics.median(q); tf = 2 * M * N * K / t / 1e6; ai, c, mem = krov(M, N, K, 4, mhz)
            rez.setdefault("roofline", []).append(dict(M=M, K=K, N=N, n=len(q), us=t, tflops=tf, ai=ai, compute=c, memorija=mem))
            print(f"{f'{M} x {K} x {N}':>20s}{len(q):8d}{t:9.1f}{tf:9.2f}{ai:8.0f}{min(c, mem):16.2f}{tf / min(c, mem):11.0%}{sum(q) / uk:15.0%}")
    with open("o3_takt_proba.json" if PROBA else "o3_roofline.json" if SAMO else "o3_takt.json", "w") as g:
        json.dump(rez, g, indent=1)


main()
