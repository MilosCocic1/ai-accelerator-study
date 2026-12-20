"""Oblast 6: osnovni baseline, batch 1 i 4, S=256. Faze odvojene; varijante naizmenicno; takt i snaga po varijanti.

  python o6_baseline.py            T4 -> o6_baseline.json   (kompilacija traje nekoliko minuta)
  python o6_baseline.py --proba    provera koda na CPU-u (bez compile varijanti; vremena ne znace nista)
"""
import time
T0 = time.perf_counter()
import json, math, statistics, sys
import torch
import transformers
from transformers import AutoModelForCausalLM
T_IMPORT = time.perf_counter() - T0
import bench
from referenca import REPO, REV, ucitaj
from metrike_t import mere

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, RUNDI, PO_BLOKU = ("cpu", 2, 1) if PROBA else ("cuda", 10, 5)
D = "referenca_proba" if PROBA else "referenca"
sinh = (lambda: None) if PROBA else torch.cuda.synchronize
TOL = dict(fp32=2e-5, fp16=3e-2)


def sat(fn):
    sinh(); t = time.perf_counter(); r = fn(); sinh()
    return (time.perf_counter() - t) * 1e3, r


def naizmenicno(var, rundi, po_bloku):
    """Svaka runda: sve varijante, pa obrnutim redom. Vraca vremena (zid, sa sync) i slotove za takt."""
    v, slot = {k: [] for k in var}, []
    for r in range(rundi):
        for k in (list(var) if r % 2 == 0 else list(var)[::-1]):
            t0 = time.perf_counter()
            for i in range(po_bloku + 2):                                  # prva 2 poziva posle smene se ne broje
                ms, _ = sat(var[k])
                if i >= 2:
                    v[k].append(ms)
            slot.append((k, t0, time.perf_counter()))
    return v, slot


@torch.no_grad()
def main():
    rez = dict(torch=torch.__version__, transformers=transformers.__version__, uredjaj="cpu" if PROBA else torch.cuda.get_device_name(0),
               faze=dict(import_s=T_IMPORT), prvi_poziv_ms={}, steady={}, decode={})
    print(f"faza import: {T_IMPORT:.1f} s")
    modeli = {}
    for d, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        t = time.perf_counter()
        if PROBA:
            mm = ucitaj(True)[0]; f = mm.model.rotary_emb.inv_freq.clone(); mm = mm.to(dt); mm.model.rotary_emb.inv_freq = f
        else:
            mm = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=dt).eval()
        t1 = time.perf_counter(); modeli[d] = mm.to(DEV); sinh()
        rez["faze"][d] = dict(ucitavanje_s=t1 - t, na_gpu_s=time.perf_counter() - t1)
        print(f"faza učitavanje {d}: {t1 - t:.1f} s, prebacivanje na uređaj {time.perf_counter() - t1:.1f} s")

    u = torch.load(f"{D}/ulazi.pt", weights_only=True)
    zl = torch.load(f"{D}/golden.pt", weights_only=True)["logiti"][0]
    g = u["golden"].to(DEV)
    f = {f"{d} eager": (lambda x, m=m: m(input_ids=x, use_cache=False).logits) for d, m in modeli.items()}
    if not PROBA:
        f |= {f"{d} compile": torch.compile(lambda x, m=m: m(input_ids=x, use_cache=False).logits) for d, m in modeli.items()}

    for B in (1, 4):
        x = g.expand(B, -1).clone()
        for k, fn in f.items():
            ms, z = sat(lambda: fn(x))
            e = mere(z[0, -zl.shape[0]:], zl)["rel"]
            rez["prvi_poziv_ms"][f"{k} B{B}"] = ms
            print(f"prvi poziv {k:13s} batch {B}: {ms:10.1f} ms | logiti prema golden-u {e:.1e}")
            if not e < TOL[k[:4]]:
                raise SystemExit("ne slaze se sa golden-om: brzina se ne meri")
            for _ in range(1 if PROBA else 20):
                fn(x)
        var = {k: (lambda fn=fn: fn(x)) for k, fn in f.items()}
        with bench.NvsmiSampler() as smp:
            v, slot = naizmenicno(var, RUNDI, PO_BLOKU)
        st = bench.split_by_variant(smp.samples, slot)
        print(f"\nsteady state, batch {B}, S 256 (zid sa sync-om)")
        for k in var:
            s = bench.summarize(v[k]); q = bench.state_summary(st.get(k, []))
            rez["steady"][f"{k} B{B}"] = dict(**s, stanje=q)
            print(f"  {k:13s} {s['median']:8.2f} ms (p10 {s['p10']:.2f}, p90 {s['p90']:.2f}, n={s['n']}) {B * 256 / s['median']:8.1f} tok/ms | "
                  + (f"{q['sm_mhz'][1]:.0f} MHz, {q['power_w'][1]:.0f} W" if q else "takt n/a"))
        print()

    for d, m in modeli.items():                                             # decode: token po token, sa kesom
        def decode(n=32):
            o = m(input_ids=g, use_cache=True); t, sled = [], o.logits[:, -1:].argmax(-1)
            for _ in range(n):
                ms, o = sat(lambda: m(input_ids=sled, cache=o.past_key_values, use_cache=True))
                sled = o.logits[:, -1:].argmax(-1); t.append(ms)
            return t
        decode(4)
        t = decode() + decode() + decode()
        s = bench.summarize(t); rez["decode"][d] = s
        print(f"decode {d} eager: {s['median']:.2f} ms po tokenu (p10 {s['p10']:.2f}, p90 {s['p90']:.2f}) = {1e3 / s['median']:.1f} tok/s")
    if not PROBA:
        rez["max_mem_MiB"] = torch.cuda.max_memory_allocated() / 2**20
        print(f"najveća zauzeta memorija (oba modela zajedno): {rez['max_mem_MiB']:.0f} MiB")
        json.dump(rez, open("o6_baseline.json", "w"), indent=1)


main()
