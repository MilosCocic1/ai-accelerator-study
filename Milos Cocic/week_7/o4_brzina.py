"""Oblast 4 (H6, H7): original naspram fused, naizmenicno u istom pokretanju.

  python o4_brzina.py            T4 -> o4_brzina.json (oko 8 minuta)
  python o4_brzina.py --proba    CPU: proverava KOD, vremena ne znace nista

  A) ceo zahtev od teksta do teksta: TTFT, ITL, E2E. Za batch 1 ide i KONTROLA: original jos jednom, pod drugim imenom
  B) jedan decode korak: host vreme i trajanje (slobodan takt), cisto GPU vreme kroz CUDA Graph (slobodan takt i 900 MHz)
Takt i snaga se citaju u posebnim rundama. Pragovi (zapisani pre merenja): ITL FP32 B1 kraci >= 15% uspeh, 10-15% nerazreseno, < 10% neuspeh.
"""
import json, statistics, sys, time
import torch, transformers
import bench, norma
from cilj import zahtev, zbirno
from metrike_t import mere
from o2_alat import kopija, smi, snimi, takt, ucitaj_model
from referenca import REPO, REV

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, D = ("cpu", "referenca_proba") if PROBA else ("cuda", "../week_5/referenca")
S, N, RUNDI, BATCH, RUNDI_B, PO = (256, 4, 3, (1, 2), 2, 3) if PROBA else (256, 32, 30, (1, 4), 12, 8)
TOL = dict(fp32=2e-5, fp16=3e-2)
NORMA = dict(original="original", fused="fused", kontrola="original")
sinh = (lambda: None) if PROBA else torch.cuda.synchronize
med = statistics.median


class LazniTokenizer:
    def __call__(self, t, max_length, **_):
        return type("E", (), dict(input_ids=torch.tensor([[int(x) for x in r.split()][:max_length] for r in t])))
    def batch_decode(self, x, **_): return [" ".join(map(str, r)) for r in x]


@torch.no_grad()
def generisi(m, tok, tekst):
    """Isti put kao u o1_cilj.py (Nedelja 6): tekst -> prefill -> N tokena, svaki stigne na host."""
    sat = time.perf_counter
    t0 = sat()
    ids = tok(tekst, return_tensors="pt", truncation=True, max_length=S).input_ids
    o = m(input_ids=ids.to(DEV), use_cache=True, logits_to_keep=1)
    tt, izl = [], []
    for i in range(N):
        s = o.logits[:, -1:].argmax(-1); v = s.tolist()                 # jedini sync u petlji, i potreban je
        tok.batch_decode(v); tt.append(sat()); izl.append(v)
        if i + 1 < N: o = m(input_ids=s, cache=o.cache, use_cache=True)
    return zahtev(t0, tt), izl


def odnos(a, b):
    """Po rundama: median ITL-a a / median ITL-a b -> (median, p10, p90)."""
    r = bench.summarize([med(x["itl"]) / med(y["itl"]) for x, y in zip(a, b)])
    return r["median"], r["p10"], r["p90"]


def deo_a(modeli, tok, tekst, rez):
    kon = [(d, B) for B in BATCH for d in modeli]
    var = {k: ["original", "fused"] + (["kontrola"] if k[1] == 1 else []) for k in kon}
    Z, prvi = {}, {}
    for (d, B), vs in var.items():
        for v in vs[:2]:
            norma.postavi(NORMA[v])
            for _ in range(2): generisi(modeli[d], tok, tekst[:B])          # warmup
    for r in range(RUNDI):
        for (d, B) in (kon if r % 2 == 0 else kon[::-1]):
            vs = var[d, B]; vs = vs[r % len(vs):] + vs[:r % len(vs)]        # svaka verzija podjednako cesto prva
            for v in vs:
                norma.postavi(NORMA[v])
                z, izl = generisi(modeli[d], tok, tekst[:B])
                Z.setdefault((d, B, v), []).append(z); prvi.setdefault((d, B, v), izl)
    norma.postavi("original")
    print(f"A) ceo zahtev, ulaz {S}, izlaz {N}, zahteva po verziji {RUNDI}; p50 / p90, ms")
    print(f"{'':20s}{'TTFT':>16s}{'ITL':>16s}{'E2E':>18s}{'decode tok/s':>14s}{'isti tokeni':>13s}")
    for (d, B), vs in var.items():
        for v in vs:
            z = zbirno(Z[d, B, v], B, S); p = lambda x: f"{z[x]['median']:.1f} / {z[x]['p90']:.1f}"
            isti = sum(a == b for x, y in zip(prvi[d, B, v], prvi[d, B, "original"]) for a, b in zip(x, y)) / (N * B)
            rez[f"A {d} B{B} {v}"] = dict(z, isti_tokeni=isti, sirovo=Z[d, B, v])
            print(f"{d} B{B} {v:12s}{p('ttft'):>16s}{p('itl'):>16s}{p('e2e'):>18s}{z['decode_tok_s']:14.1f}{isti:13.0%}")
    print("\n   ITL: ubrzanje po rundama, original / verzija: median [p10, p90]")
    for (d, B), vs in var.items():
        for v in vs[1:]:
            q = odnos(Z[d, B, "original"], Z[d, B, v]); rez[f"odnos {d} B{B} {v}"] = q
            print(f"   {d} B{B} {v:10s}{q[0]:6.3f}x [{q[1]:.3f}, {q[2]:.3f}]")
    I = lambda d, B, v, x="itl": rez[f"A {d} B{B} {v}"][x]["median"]
    for (d, B) in kon:
        print(f"   {d} B{B}: ITL kraci {1 - I(d, B, 'fused') / I(d, B, 'original'):.1%}, TTFT {1 - I(d, B, 'fused', 'ttft') / I(d, B, 'original', 'ttft'):.1%}, E2E {1 - I(d, B, 'fused', 'e2e') / I(d, B, 'original', 'e2e'):.1%}")
    k = 1 - I("fp32", 1, "fused") / I("fp32", 1, "original")
    print(f"ODLUKA PO ZAPISANOM PRAGU (FP32, batch 1): ITL kraci {k:.1%} -> {'USPEH' if k >= .15 else 'NERAZRESENO' if k >= .10 else 'NEUSPEH'}")


@torch.no_grad()
def deo_b(modeli, u, rez):
    print(f"\nB) jedan decode korak, ms\n{'':20s}{'host':>8s}{'trajanje':>10s}{'GPU':>8s}{'GPU udeo':>10s}{'GPU 900 MHz':>13s}   takt i snaga, eager / graf")
    for B in BATCH:
        for d, m in modeli.items():
            x, sl = u[:B, :S].clone(), u[:B, S:S + 1].clone()
            norma.postavi("original")
            kes = m(input_ids=x, use_cache=True, logits_to_keep=1).cache
            korak = lambda: m(input_ids=sl, cache=kopija(kes), use_cache=True).logits
            cilj = korak().clone(); rep, H, T, G = {}, {}, {}, {}
            for v in norma.VERZIJE:
                norma.postavi(v)
                rep[v], z = snimi(korak, 1, PROBA)
                for _ in range(3): rep[v]()
                sinh(); e = mere(z, cilj)["rel"]
                if not e < TOL[d]: raise SystemExit(f"{d} B{B} {v}: graf daje drugi rezultat ({e:.1e})")
            def gpu(v):
                if PROBA: t = time.perf_counter(); rep[v](); return (time.perf_counter() - t) * 1e3
                return bench.time_events(rep[v], n_rep=1, n_warmup=0)[0]
            red = lambda r: list(norma.VERZIJE)[::1 if r % 2 == 0 else -1]
            for r in range(RUNDI_B):
                for v in red(r):
                    norma.postavi(v)
                    for i in range(PO + 2):                                 # prva 2 posle promene se ne broje
                        sinh(); a = time.perf_counter(); korak(); h = time.perf_counter(); sinh(); b = time.perf_counter()
                        if i > 1: H.setdefault(v, []).append((h - a) * 1e3); T.setdefault(v, []).append((b - a) * 1e3)
                for v in red(r): G.setdefault(v, []).extend([gpu(v) for _ in range(PO + 2)][2:])
            st = {}
            for v in norma.VERZIJE:
                norma.postavi(v); st[v] = (takt(korak), takt(rep[v])) if not PROBA else (None, None)
            Z = {}
            try:
                q = None if PROBA else smi("-lgc", "900,900")
                if PROBA or (q is not None and q.returncode == 0):
                    if not PROBA: time.sleep(1)
                    for r in range(RUNDI_B):
                        for v in red(r): Z.setdefault(v, []).extend([gpu(v) for _ in range(PO + 2)][2:])
            finally:
                if not PROBA: smi("-rgc")
            for v in norma.VERZIJE:
                h, t, g = med(H[v]), med(T[v]), med(G[v])
                rez[f"B {d} B{B} {v}"] = dict(host=H[v], trajanje=T[v], gpu=G[v], gpu900=Z.get(v), stanje=st[v])
                s = " / ".join(f"{y['sm_mhz'][1]:.0f} MHz {y['power_w'][1]:.0f} W" if y else "n/a" for y in st[v])
                print(f"{d} B{B} {v:12s}{h:8.2f}{t:10.2f}{g:8.2f}{g / t:10.0%}{med(Z[v]) if Z else float('nan'):13.2f}   {s}")
            dh, dg = (med(q["original"]) - med(q["fused"]) for q in (H, G))
            print(f"{'':9s}manje za: host {dh:.2f} ms ({dh / med(H['original']):.0%}), GPU {dg:.2f} ms ({dg / med(G['original']):.0%})"
                  + (f", GPU na 900 MHz {med(Z['original']) - med(Z['fused']):.2f} ms" if Z else ""))
            del rep, z
    norma.postavi("original")


def main():
    u = torch.load(f"{D}/ulazi.pt", weights_only=True)["prozori"]
    modeli = {d: ucitaj_model(d, PROBA, DEV) for d in ("fp32", "fp16")}
    tok = LazniTokenizer() if PROBA else transformers.AutoTokenizer.from_pretrained(REPO, revision=REV)
    rez = dict(uredjaj=DEV if PROBA else torch.cuda.get_device_name(0), torch=torch.__version__, S=S, N=N, rundi=RUNDI)
    try:
        deo_a(modeli, tok, tok.batch_decode(u[:max(BATCH), :300].tolist()), rez)
        deo_b(modeli, u.to(DEV), rez)
    finally:
        norma.postavi("original")
        with open("o4_brzina_proba.json" if PROBA else "o4_brzina.json", "w") as f: json.dump(rez, f)
    print("prekidac na kraju:", norma.trenutna())


main()
