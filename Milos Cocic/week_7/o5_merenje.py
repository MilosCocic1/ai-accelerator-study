"""Oblast 5: gde izmena (mozda) ne pomaze. H8 = compile decode, H9 = FP32 prefill, batch 4.

  python o5_merenje.py            T4 -> o5_merenje.json (oko 8 minuta, vecinom kompilacija)
  python o5_merenje.py --proba    CPU: proverava KOD

Presudne mere (zapisano pre merenja):
  H8  trajanje decode koraka uz compile, FP32 B1, slobodan takt: kraci >= 5% obara H8
  H9  trajanje samog prefill-a, eager, FP32 B4, slobodan takt:   kraci >  5% obara H9
Ostali redovi (900 MHz, posle decode-a, FP16, batch 1) sluze za objasnjenje, ne za presudu.
"""
import json, statistics, sys, time
import torch
from transformers import StaticCache
import bench, norma
from metrike_t import mere
from o2_alat import kopija, smi, snimi, takt, ucitaj_model

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, D = ("cpu", "referenca_proba") if PROBA else ("cuda", "../week_5/referenca")
RUNDI, K, RUNDI_P, PO = (2, 4, 2, 2) if PROBA else (16, 16, 16, 4)
S, MAXL, TOL = 256, 320, dict(fp32=2e-5, fp16=3e-2)
sinh = (lambda: None) if PROBA else torch.cuda.synchronize
med = statistics.median


def kerneli(fn, put="o5_trace_tmp.json"):
    if PROBA: fn(); return None, None
    import trace_map
    rows, s, _ = trace_map.profile_callable(fn, warmup=2, steps=1, trace_path=put, record_shapes=False)
    return s.n_kernels, [(r.top_op, r.device_op, r.dur_us) for r in rows if r.kind == "kernel"]


def gpu_ms(rep):
    if PROBA: t = time.perf_counter(); rep(); return (time.perf_counter() - t) * 1e3
    return bench.time_events(rep, n_rep=1, n_warmup=0)[0]


def backend(zapis):
    """Isti Inductor kao podrazumevani rezim, uz zapis: da li snimljeni graf zaista sadrzi rms_norm."""
    ind = torch._TorchCompileInductorWrapper("default", None, None)
    def b(gm, ex):
        zapis.append(sum("rms_norm" in str(n.target) for n in gm.graph.nodes)); return ind(gm, ex)
    return b


@torch.no_grad()
def compile_decode(m, d, u, rez):
    x, sl = u[:1, :S], u[:1, S:S + K]
    norma.postavi("original")
    st = StaticCache(config=m.config, max_cache_len=MAXL)
    m(input_ids=x, cache=st, use_cache=True, logits_to_keep=1)
    nazad = lambda n: [l.crop(-n) for l in st.layers]
    # dve ODVOJENE funkcije: kompajliran kod se cuva uz funkciju i ne primecuje promenu prekidaca (o5_primer.py)
    def korak_o(t): return m(input_ids=t, cache=st, use_cache=True).logits
    def korak_f(t): return m(input_ids=t, cache=st, use_cache=True).logits
    zap = dict(original=[], fused=[])
    C = dict(original=torch.compile(korak_o, backend=backend(zap["original"])), fused=torch.compile(korak_f, backend=backend(zap["fused"])))
    ver = dict(original="original", fused="fused", kontrola="original")

    def prodji(v):
        norma.postavi(ver[v]); z, H, T = [], [], []
        for i in range(K):
            t = sl[:, i:i + 1].clone()
            sinh(); a = time.perf_counter(); o = C[ver[v]](t); h = time.perf_counter(); sinh(); b = time.perf_counter()
            z.append(o.clone()); H.append((h - a) * 1e3); T.append((b - a) * 1e3)
        nazad(K)
        return torch.cat(z, 1), H, T

    cilj = m(input_ids=u[:1, :S + K], use_cache=False).logits[:, S:]
    print(f"\nA) {d}: compile + staticki kes, decode, batch 1")
    for v in ("original", "fused"):
        t = time.perf_counter(); prodji(v); s = time.perf_counter() - t
        e = mere(prodji(v)[0], cilj)["rel"]
        print(f"   {v:9s} kompilacija {s:5.1f} s | grafova {len(zap[v])}, rms_norm u grafu {zap[v]} | prema punom prolazu {e:.1e}")
        if not e < TOL[d] or bool(sum(zap[v])) != (v == "fused"): raise SystemExit("pogresan rezultat ili pogresna verzija; vreme se ne meri")
    H, T, R = {v: [] for v in ver}, {v: [] for v in ver}, {v: [] for v in ver}
    with torch.compiler.set_stance("fail_on_recompile"):
        for r in range(RUNDI):
            vs = list(ver); vs = vs[r % 3:] + vs[:r % 3]
            for v in vs:
                _, h, t = prodji(v); H[v] += h[2:]; T[v] += t[2:]; R[v].append(med(t[2:]))
        print(f"   {'':10s}{'host':>8s}{'trajanje p50 / p90':>21s}{'GPU':>8s}{'kernela':>9s}   original / verzija po rundama [p10, p90]")
        for v in ver:
            norma.postavi(ver[v]); t1 = sl[:, :1].clone(); fn = lambda: C[ver[v]](t1)
            if v != "kontrola":
                rep, _ = snimi(fn, 1, PROBA); nazad(1 if PROBA else 3)
                g = []
                for _ in range(4 if PROBA else 60): g.append(gpu_ms(rep)); nazad(1)
                n, _k = kerneli(fn); nazad(1 if PROBA else 3)
            else: g, n = [], None                                           # kontrola: GPU i kerneli se ne mere ponovo
            q, od = bench.summarize(T[v]), bench.summarize([a / b for a, b in zip(R["original"], R[v])])
            rez[f"A {d} {v}"] = dict(host=H[v], trajanje=T[v], gpu=g, kernela=n, odnos=od)
            print(f"   {v:10s}{med(H[v]):8.2f}{q['median']:13.2f} / {q['p90']:.2f}{f'{med(g):.2f}' if g else '-':>8s}{str(n) if n else '-':>9s}   {od['median']:.3f}x [{od['p10']:.3f}, {od['p90']:.3f}]")
    k = 1 - med(T["fused"]) / med(T["original"])
    print(f"   korak kraci {k:.1%}" + (f" -> H8 {'OBORENA' if k >= .05 else 'stoji' if k > -.05 else 'stoji, ali je fused SPORIJI bar 5%'}" if d == "fp32" else ""))
    norma.postavi("original")


@torch.no_grad()
def prefill(m, d, B, u, rez):
    x, sl = u[:B, :S].clone(), u[:B, S:S + 1].clone()
    fn = lambda: m(input_ids=x, use_cache=True, logits_to_keep=1)
    V = list(norma.VERZIJE); red = lambda r: V[::1 if r % 2 == 0 else -1]
    norma.postavi("original"); kes = fn().cache; rep = {}
    for v in V:
        norma.postavi(v)
        for _ in range(3): fn()
        rep[v], _ = snimi(lambda: fn().logits, 1, PROBA)
    def jednom():
        sinh(); a = time.perf_counter(); fn(); h = time.perf_counter(); sinh(); return (h - a) * 1e3, (time.perf_counter() - a) * 1e3
    R = {}
    def runda(stanje, posle_decode=False):
        for r in range(RUNDI_P):
            for v in red(r):
                norma.postavi(v)
                for i in range(PO + 1):
                    if posle_decode:                                        # kao u pravom zahtevu: pre prefill-a GPU radi decode i uglavnom ceka
                        for _ in range(2 if PROBA else 12): m(input_ids=sl, cache=kopija(kes), use_cache=True).logits[:, -1].argmax(-1).tolist()
                    h, t = jednom()
                    if i: R.setdefault((stanje, v, "host"), []).append(h); R.setdefault((stanje, v, "trajanje"), []).append(t)
                if not posle_decode:
                    for i in range(PO + 1):
                        g = gpu_ms(rep[v])
                        if i: R.setdefault((stanje, v, "gpu"), []).append(g)
    runda("slobodan")
    if B == 4 and d == "fp32": runda("posle decode-a", True)
    st = {}
    for v in V:
        norma.postavi(v); st[v] = None if PROBA else takt(fn)
    try:
        q = None if PROBA else smi("-lgc", "900,900")
        if PROBA or (q is not None and q.returncode == 0):
            if not PROBA: time.sleep(1)
            runda("900 MHz")
            if B == 4:
                for v in V:
                    norma.postavi(v); n, ks = kerneli(fn, f"o5_trace_prefill_{d}_{v}.json")
                    if ks:
                        mm = sum(t for o, k, t in ks if o and ("linear" in o or "matmul" in o)); nn = sum(t for o, k, t in ks if o and "rms_norm" in o)
                        rez[f"trace {d} {v}"] = dict(kernela=n, zbir=sum(t for *_, t in ks) / 1e3, matmul=mm / 1e3, rms_norm=nn / 1e3)
    finally:
        if not PROBA: smi("-rgc")
    print(f"\nB) {d} prefill, batch {B}, eager, ms (p50)      host orig / fused   trajanje orig / fused   kraci      GPU orig / fused   kraci")
    for s in dict.fromkeys(k[0] for k in R):
        f = lambda v, x: med(R[s, v, x]) if (s, v, x) in R else float("nan")
        a = [(f("original", x), f("fused", x)) for x in ("host", "trajanje", "gpu")]
        print(f"   {s:38s}{a[0][0]:8.2f} / {a[0][1]:6.2f}{a[1][0]:13.2f} / {a[1][1]:6.2f}{1 - a[1][1] / a[1][0]:10.1%}{a[2][0]:13.2f} / {a[2][1]:6.2f}{1 - a[2][1] / a[2][0]:8.1%}")
    for v in V:
        if st[v]: print(f"   takt {v}: {st[v]['sm_mhz'][1]:.0f} MHz {st[v]['power_w'][1]:.0f} W")
        t = rez.get(f"trace {d} {v}") if B == 4 else None                   # trace se snima samo za batch 4
        if t: print(f"   kerneli na 900 MHz, {v:9s}{t['kernela']:5d}, zbir {t['zbir']:.2f} ms (matmul {t['matmul']:.2f}, F.rms_norm {t['rms_norm']:.2f}, ostalo {t['zbir'] - t['matmul'] - t['rms_norm']:.2f})")
    if B == 4 and d == "fp32":
        k = 1 - med(R["slobodan", "fused", "trajanje"]) / med(R["slobodan", "original", "trajanje"])
        print(f"   presudna mera: kraci {k:.1%} -> H9 {'OBORENA' if k > .05 else 'stoji'}")
    rez[f"B {d} B{B}"] = {" | ".join(k): v for k, v in R.items()}; rez[f"B {d} B{B} stanje"] = st
    norma.postavi("original")


def main():
    u, rez = torch.load(f"{D}/ulazi.pt", weights_only=True)["prozori"].to(DEV), {}
    try:
        for d in ("fp32", "fp16"):
            m = ucitaj_model(d, PROBA, DEV)
            for B in (4, 1): prefill(m, d, B, u, rez)
            compile_decode(m, d, u, rez)
            del m
    finally:
        norma.postavi("original")
        with open("o5_merenje_proba.json" if PROBA else "o5_merenje.json", "w") as f: json.dump(rez, f)
    print("\nprekidac na kraju:", norma.trenutna())


main()
