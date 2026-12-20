"""Oblast 5: eager naspram torch.compile (podrazumevani rezim, bez CUDA Graph-a).

  python o5_compile.py            T4 -> o5_compile.json, o5_trace_eager_900.json, o5_trace_compile_900.json
  python o5_compile.py --proba    CPU: proverava KOD (deo A nema kernele, pa se preskace)

  A (H4)  prefill FP32 B1, S = 256, kao u Nedelji 5. Dva faktora: rezim (eager / compile) x takt (slobodan / 900 MHz)
  B       decode B1: eager + rastuci kes | eager + staticki kes | compile + staticki kes. Prvo ispravnost, pa vreme
"""
import json, statistics, sys, time
import torch
from transformers import StaticCache
import bench
from metrike_t import mere
from o2_alat import kopija, smi, snimi, takt, ucitaj_model
from roofline import matmuli_iz_tracea

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, RUNDI, K = ("cpu", 2, 4) if PROBA else ("cuda", 12, 16)
D = "referenca_proba" if PROBA else "../week_5/referenca"
TOL = dict(fp32=2e-5, fp16=3e-2)
S, MAXL, KORAKA = 256, 320, 5
sinh = (lambda: None) if PROBA else torch.cuda.synchronize


def sazmi(put):
    """Trace -> ms po koraku: zbir svih kernela, matmul, ostalo; i po obliku matmul-a."""
    with open(put) as f:
        ev = json.load(f)["traceEvents"]
    k = [e["dur"] for e in ev if e.get("cat") == "kernel"]
    mm, br = matmuli_iz_tracea(ev), matmuli_iz_tracea(ev, broj=True)
    m = sum(sum(v) for v in mm.values())
    return dict(kernela=len(k) / KORAKA, ukupno=sum(k) / KORAKA / 1e3, matmul=m / KORAKA / 1e3, ostalo=(sum(k) - m) / KORAKA / 1e3,
                oblik={" x ".join(map(str, o)): statistics.median(v) for o, v in mm.items()},
                kernela_po_mm={" x ".join(map(str, o)): {str(n): v.count(n) / KORAKA for n in sorted(set(v))} for o, v in br.items()})


def deo_a(m, x, rez):
    import trace_map
    fn = {"eager": lambda: m(input_ids=x, use_cache=False).logits}
    c = torch.compile(fn["eager"]); fn["compile"] = lambda: c()
    e = mere(fn["compile"](), fn["eager"]())["rel"]
    print(f"A) H4: prefill FP32 B1, S = {S}; compile prema eager {e:.1e}")
    if not e < TOL["fp32"]: raise SystemExit("compile daje drugi rezultat; vreme se ne meri")
    for _ in range(10): fn["eager"](); fn["compile"]()
    svi = {}
    try:
        for nivo in ("slobodan", "900"):
            if nivo == "900":
                r = smi("-lgc", "900,900")
                if r is None or r.returncode: raise SystemExit("takt ne moze da se zakljuca: H4 ostaje nerazresena")
            for i, v in enumerate(("eager", "compile", "compile", "eager")):
                put = f"o5_trace_{v}_{nivo}.json"
                trace_map.profile_callable(fn[v], warmup=10, steps=KORAKA, trace_path=put)
                svi.setdefault((nivo, v), []).append(sazmi(put))
            for v in fn: svi[nivo, v][0]["stanje"] = takt(fn[v])
    finally:
        smi("-rgc")
    P = lambda n, v, k: statistics.fmean(s[k] for s in svi[n, v])
    print(f"{'takt':>10s}{'rezim':>9s}{'kernela':>9s}{'zbir ms':>9s}{'matmul':>8s}{'ostalo':>8s}   zbir po pokretanju      takt bez profilera")
    for (n, v), s in svi.items():
        q = s[0]["stanje"]
        print(f"{n:>10s}{v:>9s}{P(n, v, 'kernela'):9.0f}{P(n, v, 'ukupno'):9.2f}{P(n, v, 'matmul'):8.2f}{P(n, v, 'ostalo'):8.2f}   "
              f"{' / '.join(f'{a['ukupno']:.2f}' for a in s):22s}  {q['sm_mhz'][1]:.0f} MHz {q['power_w'][1]:.0f} W" if q else "n/a")
    print("\nodnos compile / eager:")
    for n in ("slobodan", "900"):
        print(f"{n:>10s}: " + ", ".join(f"{k} {P(n, 'compile', k) / P(n, 'eager', k):.3f}" for k in ("ukupno", "matmul", "ostalo")))
    print("\nisti matmul, us (median)          slobodan eager / compile        900 eager / compile   odnos na 900")
    for o in svi["900", "eager"][0]["oblik"]:
        g = lambda n, v: statistics.fmean(s["oblik"].get(o, float("nan")) for s in svi[n, v])
        print(f"{o:>24s}{g('slobodan', 'eager'):18.1f} / {g('slobodan', 'compile'):6.1f}{g('900', 'eager'):19.1f} / {g('900', 'compile'):6.1f}{g('900', 'compile') / g('900', 'eager'):13.3f}")
    r = P("900", "compile", "matmul") / P("900", "eager", "matmul")
    print("H4:", "PODRZANA: isti matmul na istom taktu traje isto (do 3%)" if abs(r - 1) <= .03 else
          "OBORENA: isti matmul na istom taktu traje razlicito (preko 10%)" if abs(r - 1) > .1 else "NERAZRESENA (3-10%)")
    print("kernela po jednom matmul-u, eager:", svi["900", "eager"][0]["kernela_po_mm"])
    print("kernela po jednom matmul-u, compile:", svi["900", "compile"][0]["kernela_po_mm"])
    rez["A"] = {f"{v} {n}": s for (n, v), s in svi.items()}


def deo_b(m, d, u, rez):
    x, sl = u[:1, :S], u[:1, S:S + K]
    kes = m(input_ids=x, use_cache=True, logits_to_keep=1).cache
    st = StaticCache(config=m.config, max_cache_len=MAXL)
    m(input_ids=x, cache=st, use_cache=True, logits_to_keep=1)
    korak = lambda t, c: m(input_ids=t, cache=c, use_cache=True).logits
    ck = torch.compile(korak)
    nazad = lambda n: [l.crop(-n) for l in st.layers]

    def prodji(v, i0=0):
        """K koraka decode-a; vraca (logiti, host ms, trajanje ms). Vracanje kesa je van merenja."""
        c, f, z, H, T = kopija(kes) if v == "eager rastuci" else st, ck if "compile" in v else korak, [], [], []
        for i in range(K):
            t = sl[:, i:i + 1].clone()
            sinh(); a = time.perf_counter(); o = f(t, c); h = time.perf_counter(); sinh(); b = time.perf_counter()
            z.append(o.clone()); H.append((h - a) * 1e3); T.append((b - a) * 1e3)
        if c is st: nazad(K)
        return torch.cat(z, 1), H, T

    var = ("eager rastuci", "eager staticki", "compile staticki")
    cilj = m(input_ids=u[:1, :S + K], use_cache=False).logits[:, S:]
    t = time.perf_counter(); prodji("compile staticki"); prvi = time.perf_counter() - t
    print(f"\nB) decode {d} B1, kes {MAXL} mesta, {K} uzastopnih tokena; prvih {K} koraka sa kompilacijom {prvi:.1f} s")
    for v in var:
        e = mere(prodji(v)[0], cilj)["rel"]
        print(f"   {v:17s} prema punom prolazu bez kesa {e:.1e}")
        if not e < TOL[d]: raise SystemExit("pogresan rezultat; vreme se ne meri")
    H, T = {v: [] for v in var}, {v: [] for v in var}
    with torch.compiler.set_stance("fail_on_recompile"):                    # ako se graf ponovo kompajlira, merenje pada
        for v in var: prodji(v)
        for r in range(RUNDI):
            for v in (var if r % 2 == 0 else var[::-1]):
                _, h, t = prodji(v); H[v] += h[1:]; T[v] += t[1:]
        print(f"   {'':17s}{'host p50':>9s}{'trajanje p50 / p90':>21s}{'GPU (graf)':>12s}{'GPU udeo':>10s}{'kernela':>9s}")
        for v in var:
            c0 = kopija(kes) if v == "eager rastuci" else st
            f = ck if "compile" in v else korak
            t1 = sl[:, :1].clone()
            fn = (lambda: f(t1, kopija(kes))) if v == "eager rastuci" else (lambda: f(t1, st))
            vrati = (lambda n: None) if v == "eager rastuci" else nazad
            rep, _ = snimi(fn, 1, PROBA); vrati(1 if PROBA else 3)          # snimi() pre snimanja izvrsi 3 koraka
            g = []
            for _ in range(5 if PROBA else 60):
                if PROBA: sinh(); a = time.perf_counter(); rep(); g.append((time.perf_counter() - a) * 1e3)
                else: g.append(bench.time_events(rep, n_rep=1, n_warmup=0)[0])
                vrati(1)
            n = None
            if not PROBA:
                import trace_map
                _, s, _ = trace_map.profile_callable(fn, warmup=2, steps=1, trace_path="o5_trace_tmp.json", record_shapes=False); n = s.n_kernels; vrati(3)
            q, gm = bench.summarize(T[v]), statistics.median(g)
            rez[f"B {d} {v}"] = dict(host=H[v], trajanje=T[v], graf=g, kernela=n)
            print(f"   {v:17s}{statistics.median(H[v]):9.2f}{q['median']:13.2f} / {q['p90']:.2f}{gm:12.2f}{gm / q['median']:10.0%}{str(n):>9s}")
    rez[f"B {d} prvi_s"] = prvi


@torch.no_grad()
def main():
    u, rez = torch.load(f"{D}/ulazi.pt", weights_only=True)["prozori"].to(DEV), {}
    m = ucitaj_model("fp32", PROBA, DEV)
    if not PROBA: deo_a(m, u[:1, :S].clone(), rez)
    deo_b(m, "fp32", u, rez)
    del m
    deo_b(ucitaj_model("fp16", PROBA, DEV), "fp16", u, rez)
    with open("o5_compile_proba.json" if PROBA else "o5_compile.json", "w") as f:
        json.dump(rez, f)


main()
