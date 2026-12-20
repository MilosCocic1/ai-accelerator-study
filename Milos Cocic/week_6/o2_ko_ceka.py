"""Oblast 2 (H1): ceo korak, eager naspram CUDA Graph-a. Menja se JEDNA stvar: ko salje kernele. Isti operatori, isti ulazi.

  python o2_ko_ceka.py            T4 -> o2_ko_ceka.json, o2_trace_decode_*.json
  python o2_ko_ceka.py --proba    CPU: proverava KOD (umesto CUDA Graph-a pokrece isti korak)

Vreme i takt se mere u ODVOJENIM rundama: uzorkovanje takta u Oblasti 1 podiglo je ITL za 4-9%.
"""
import copy, json, statistics, sys, time
import torch
import bench
from metrike_t import mere
from referenca import REPO, REV, ucitaj

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, RUNDI, PO, TAKT_S = ("cpu", 1, 2, 0.1) if PROBA else ("cuda", 10, 5, 1.5)
D = "referenca_proba" if PROBA else "../week_5/referenca"
TOL = dict(fp32=2e-5, fp16=3e-2)
sinh = (lambda: None) if PROBA else torch.cuda.synchronize


def kopija(cache):
    """Nov omotac oko ISTIH tenzora: DynamicLayer.update pravi nov tenzor (torch.cat), pa original ostaje netaknut."""
    c = copy.copy(cache); c.layers = [copy.copy(x) for x in cache.layers]
    return c


def eager_korak(fn):
    sinh(); t = time.perf_counter(); fn(); h = time.perf_counter(); sinh()
    return (h - t) * 1e3, (time.perf_counter() - t) * 1e3


def snimi(fn, k=1):
    """CUDA Graph sa k koraka -> (replay, izlaz)."""
    if PROBA:
        return fn, fn()
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(k): z = fn()
    return g.replay, z


def graf_ms(replay):
    if PROBA:
        return eager_korak(replay)[1]
    s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize(); s.record(); replay(); e.record(); e.synchronize()
    return s.elapsed_time(e)


def takt(fn):
    """Posebna runda: isti rad bez merenja vremena, samo takt i snaga (prvih 0,5 s se baca)."""
    with bench.NvsmiSampler(period_s=0.1) as smp:
        t = time.perf_counter()
        while time.perf_counter() - t < TAKT_S:
            fn(); sinh()
    return bench.state_summary([x for x in smp.samples if x["t"] - t > TAKT_S / 3])


def klasa(u):
    return "host" if u < 0.5 else "GPU" if u > 0.8 else "mesovito"       # pragovi zapisani pre merenja


@torch.no_grad()
def main():
    u, rez = torch.load(f"{D}/ulazi.pt", weights_only=True)["prozori"].to(DEV), {}
    print(f"{'':20s}{'host salje':>11s}{'trajanje p50 / p90':>21s}{'CUDA Graph':>12s}{'GPU udeo':>10s}  klasa      takt eager / graf")
    for d, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        if PROBA:
            m = ucitaj(True)[0]; f = m.model.rotary_emb.inv_freq.clone(); m = m.to(dt); m.model.rotary_emb.inv_freq = f
        else:
            from transformers import AutoModelForCausalLM
            m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=dt).eval().to(DEV)
        for B in (1, 4, 8):
            x = u[:B, :256].clone(); sled = u[:B, 256:257].clone()
            kes = m(input_ids=x, use_cache=True, logits_to_keep=1).cache
            for faza, fn in (("prefill", lambda: m(input_ids=x, use_cache=True, logits_to_keep=1).logits),
                             ("decode", lambda: m(input_ids=sled, cache=kopija(kes), use_cache=True).logits)):
                ime = f"{d} B{B} {faza}"
                for _ in range(5): fn()
                cilj = fn().clone()
                rep, z = snimi(fn)
                for _ in range(3): rep()
                sinh()
                e = mere(z, cilj)["rel"]
                if not e < TOL[d]:
                    raise SystemExit(f"{ime}: CUDA Graph daje drugi rezultat ({e:.1e}); vreme se ne meri")
                host, uk, gr = [], [], []
                for r in range(RUNDI):
                    for v in ("eg" if r % 2 == 0 else "ge"):
                        for i in range(PO + 2):                             # prva 2 posle smene se ne broje
                            if v == "e":
                                h, t = eager_korak(fn)
                                if i > 1: host.append(h); uk.append(t)
                            else:
                                t = graf_ms(rep)
                                if i > 1: gr.append(t)
                s, g = bench.summarize(uk), bench.summarize(gr)
                q = takt(fn), takt(rep)
                ud = g["median"] / s["median"]
                rez[ime] = dict(host=bench.summarize(host), eager=s, graf=g, gpu_udeo=ud, klasa=klasa(ud), razlika=e, takt_eager=q[0], takt_graf=q[1],
                                sirovo=dict(host=host, eager=uk, graf=gr))
                print(f"{ime:20s}{statistics.median(host):11.2f}{s['median']:12.2f} / {s['p90']:.2f}{g['median']:12.2f}{ud:10.0%}  {klasa(ud):9s}  "
                      + " / ".join(f"{y['sm_mhz'][1]:.0f} MHz {y['power_w'][1]:.0f} W" if y else "n/a" for y in q))
                if ime == "fp32 B1 decode":                                 # kontrola: da li ivice grafa kvare merenje?
                    r4, _ = snimi(fn, 4)
                    for _ in range(3): graf_ms(r4)
                    k4 = statistics.median(graf_ms(r4) for _ in range(5 if PROBA else 30)) / (1 if PROBA else 4)
                    rez["kontrola_graf_x4"] = k4
                    print(f"{'':20s}kontrola: 4 koraka u jednom grafu daju {k4:.2f} ms po koraku")
                    del r4
                del rep, z
            if B == 1 and not PROBA:
                import trace_map
                _, s, _ = trace_map.profile_callable(lambda: m(input_ids=sled, cache=kopija(kes), use_cache=True).logits,
                                                     steps=1, trace_path=f"o2_trace_decode_{d}.json", record_shapes=False)
                rez[f"trace {d} decode"] = dict(kernela=s.n_kernels, zbir_ms=s.kernel_sum_us / 1e3, sync=s.syncs_by_name, zauzet=s.gpu_busy_frac)
                print(f"{'':20s}trace decode {d}: {s.n_kernels} kernela, zbir {s.kernel_sum_us / 1e3:.2f} ms, sync {s.syncs_by_name} (pod profilerom)")
        del m
    json.dump(rez, open("o2_ko_ceka_proba.json" if PROBA else "o2_ko_ceka.json", "w"), indent=1)


main()
