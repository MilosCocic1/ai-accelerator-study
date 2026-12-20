"""Oblast 4 (H3): na sta host trosi vreme u decode-u (eager, batch 1).

  python o4_host.py            T4 -> o4_host.json
  python o4_host.py --proba    CPU: proverava KOD
  python o4_host.py --petlja   samo vrti decode 20 s (za py-spy)

  ceo        model kakav jeste
  bez norme  LlamaRMSNorm.forward vraca ulaz. Izlaz je POGRESAN: sluzi samo da se izmeri cena, ovo nije optimizacija
  operatori  isti operatori, istim redom, nad istim tenzorima, bez koda biblioteke
"""
import json, statistics, sys, time
import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import bench
from host_alat import POGLED, Snimi, Uzorkuj, ime, ponovi
from o2_alat import kopija, ucitaj_model

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV, RUNDI, PO = ("cpu", 2, 2) if PROBA else ("cuda", 24, 5)
D = "referenca_proba" if PROBA else "../week_5/referenca"
sinh = (lambda: None) if PROBA else torch.cuda.synchronize
ORIG = LlamaRMSNorm.forward


def meri(fn):
    sinh(); t = time.perf_counter(); fn(); h = time.perf_counter(); sinh()
    return (h - t) * 1e3, (time.perf_counter() - t) * 1e3


def goli(fn, n=50, rundi=20):
    """Host us po pozivu; sync na svakih n da red na GPU-u ne bude pun."""
    t = []
    for _ in range(rundi):
        sinh(); a = time.perf_counter()
        for _ in range(n): fn()
        t.append((time.perf_counter() - a) / n * 1e6)
    sinh()
    return statistics.median(t)


@torch.no_grad()
def main():
    u, rez = torch.load(f"{D}/ulazi.pt", weights_only=True)["prozori"].to(DEV), {}
    for d in ("fp32", "fp16"):
        m = ucitaj_model(d, PROBA, DEV)
        s1 = u[:1, 256:257].clone()
        kes = m(input_ids=u[:1, :256].clone(), use_cache=True, logits_to_keep=1).cache
        korak = lambda: m(input_ids=s1, cache=kopija(kes), use_cache=True).logits
        if "--petlja" in sys.argv:
            t = time.perf_counter()
            while time.perf_counter() - t < (3 if PROBA else 20): korak(); sinh()
            return

        def bez():
            LlamaRMSNorm.forward = lambda self, x: x
            try: return korak()
            finally: LlamaRMSNorm.forward = ORIG

        with Snimi() as a: z = korak()
        with Snimi() as b: bez()
        if not torch.equal(ponovi(a.niz).reshape(z.shape), z):
            raise SystemExit("ponovljeni operatori ne daju isti izlaz; vreme se ne meri")
        n = lambda s: sum(ime(f) not in POGLED for f, *_ in s.niz)
        na, nb = n(a), n(b)
        var = {"ceo": korak, "bez norme": bez, "operatori": lambda: ponovi(a.niz)}
        for f in var.values():
            for _ in range(5): f()
        host, uk = {k: [] for k in var}, {k: [] for k in var}
        for r in range(RUNDI):
            for k in (list(var) if r % 2 == 0 else list(var)[::-1]):
                for i in range(PO + 1):                                     # prvi posle smene se ne broji
                    h, t = meri(var[k])
                    if i: host[k].append(h); uk[k].append(t)
        S = {k: bench.summarize(v) for k, v in host.items()}
        print(f"\n=== decode {d}, batch 1, eager ===\n{'':12s}{'operatora':>10s}{'+ pogleda':>10s}{'host p50 / p90 ms':>21s}{'trajanje p50 ms':>17s}")
        for k, niz, c in (("ceo", a.niz, na), ("bez norme", b.niz, nb), ("operatori", a.niz, na)):
            print(f"{k:12s}{c:10d}{len(niz) - c:10d}{S[k]['median']:13.2f} / {S[k]['p90']:.2f}{statistics.median(uk[k]):17.2f}")
        c, nn, o = (S[k]["median"] for k in var)
        pad = 1 - nn / c
        par = [1 - statistics.median(host["bez norme"][i * PO:(i + 1) * PO]) / statistics.median(host["ceo"][i * PO:(i + 1) * PO]) for i in range(RUNDI)]
        q = bench.summarize(par)
        print(f"H3: bez RMSNorm-a host je kraci za {c - nn:.2f} ms = {pad:.0%} (po rundama p10 {q['p10']:.0%}, p90 {q['p90']:.0%}); operatora je manje {1 - nb / na:.0%}"
              f" -> {'POTVRDJENA (>= 15%)' if pad >= .15 else 'OBORENA (< 5%)' if pad < .05 else 'NERAZRESENA (5-15%)'}")
        print(f"    po uklonjenom operatoru {(c - nn) / (na - nb) * 1e3:.1f} us, prosek celog modela {c / na * 1e3:.1f} us")
        print(f"kod biblioteke (ceo - operatori): {c - o:.2f} ms = {1 - o / c:.0%}")

        with Uzorkuj() as uz:                                               # posebno pokretanje, ne ulazi u vremena iznad
            for _ in range(20 if PROBA else 250):
                uz.ukljuceno = True; korak(); uz.ukljuceno = False; sinh()
        N = sum(uz.deo.values())
        print(f"uzorkovanje steka ({N} uzoraka): deo modela")
        for k, v in uz.deo.most_common(): print(f"  {v / N:5.0%}  {k}")
        print("linija koda na vrhu steka (ukljucuje C++ operaciju koju je pozvala)")
        for k, v in uz.list.most_common(8): print(f"  {v / N:5.0%}  {k}")
        rez[d] = dict(operatora=na, bez_norme=nb, pogleda=len(a.niz) - na, host=host, trajanje=uk, pad=pad, pad_po_rundama=par, deo=uz.deo, list=uz.list, uzoraka=N)

        if d == "fp32":
            x, w, f2 = torch.randn(1, 1, 576, device=DEV), torch.randn(576, 576, device=DEV), torch.randn(1, 576, device=DEV)
            mul = torch.ops.aten.mul.Tensor
            ops = {"transpose (pogled, bez kernela)": lambda: x.transpose(0, 1), "x * x": lambda: x * x, "isto preko torch.ops (kao 'operatori')": lambda: mul(x, x),
                   "x.pow(2)": lambda: x.pow(2), "x.mean(-1, keepdim)": lambda: x.mean(-1, keepdim=True), "torch.rsqrt(x)": lambda: torch.rsqrt(x), "torch.mm 1 x 576 x 576": lambda: torch.mm(f2, w)}
            rez["goli_us"] = {k: goli(f) for k, f in ops.items()}
            print("goli PyTorch pozivi, host us po pozivu:")
            for k, v in rez["goli_us"].items(): print(f"  {v:6.1f}  {k}")
    with open("o4_host_proba.json" if PROBA else "o4_host.json", "w") as f:
        json.dump(rez, f)


main()
