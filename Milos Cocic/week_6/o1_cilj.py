"""Oblast 1: ciljne metrike (TTFT, ITL, E2E, protok) od teksta do teksta. Eager; FP32 i FP16; batch 1, 4, 8.

  python o1_cilj.py            T4 -> o1_cilj.json (sve vremenske oznake i sazetak)
  python o1_cilj.py --proba    CPU, mala nasumicna verzija: proverava KOD, vremena ne znace nista

Redosled: 1) kvalitet (logit, pa perplexity KROZ decode put)  2) merenje, varijante naizmenicno.
Referenca se samo cita, iz ../week_5/referenca.
"""
import json, statistics, sys, time
import torch, transformers
import bench
from cilj import zahtev, zbirno
from metrika import perplexity
from metrike_t import mere
from referenca import REPO, REV, ucitaj

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV = "cpu" if PROBA else "cuda"
D = "referenca_proba" if PROBA else "../week_5/referenca"
S, N, RUNDI, BATCH = (256, 4, 2, (1, 4)) if PROBA else (256, 32, 30, (1, 4, 8))
TOL_LOGIT, TOL_PPL = dict(fp32=2e-5, fp16=3e-2), dict(fp32=1e-5, fp16=5e-3)      # iz Nedelje 5, nepromenjeno


class LazniTokenizer:
    """Samo za --proba: tekst su brojevi tokena."""
    def __call__(self, t, max_length, **_):
        return type("E", (), dict(input_ids=torch.tensor([[int(x) for x in r.split()][:max_length] for r in t])))
    def batch_decode(self, x, **_):
        return [" ".join(map(str, r)) for r in x]


@torch.no_grad()
def kvalitet(m, d, u):
    """Perplexity samo kroz prefill ne vidi gresku u KV kesu. Ovde tokeni idu jedan po jedan (teacher forcing)."""
    zl = torch.load(f"{D}/golden.pt", weights_only=True)["logiti"]
    z = m(input_ids=u["golden"].to(DEV), use_cache=True, logits_to_keep=1).logits
    e = mere(z[0, -1:], zl[0, -1:])["rel"]
    P, K = 64, 72 if PROBA else 192
    w = u["prozori"][:2].to(DEV)
    o = m(input_ids=w[:, :P], use_cache=True, logits_to_keep=1)
    nll = []
    for t in range(P, K):
        nll.append(-torch.log_softmax(o.logits[:, -1].double(), -1).gather(-1, w[:, t:t + 1]))
        o = m(input_ids=w[:, t:t + 1], cache=o.cache, use_cache=True)
    a = perplexity([torch.cat(nll, 1)])
    r = perplexity([torch.load(f"{D}/nll.pt", weights_only=True)[:2, P - 1:K - 1]])
    print(f"kvalitet {d}: poslednji logit prema golden-u {e:.1e} | perplexity kroz decode {a:.5f}, referenca {r:.5f}, razlika {a / r - 1:+.1e}")
    if not (e < TOL_LOGIT[d] and abs(a / r - 1) < TOL_PPL[d]):
        raise SystemExit("KVALITET PAO: brzina se ne meri")
    return dict(logit_rel=e, ppl_decode=a, ppl_ref=r, n_tokena=2 * (K - P))


@torch.no_grad()
def generisi(m, tok, tekst):
    """Put kao kod korisnika: tekst -> tokeni -> prefill -> N tokena, svaki stigne na host i postane tekst."""
    sat = time.perf_counter
    t0 = sat()
    ids = tok(tekst, return_tensors="pt", truncation=True, max_length=S).input_ids
    t1 = sat()
    o = m(input_ids=ids.to(DEV), use_cache=True, logits_to_keep=1)     # kao generate(): transformers 5.27.1, generation/utils.py:2955
    t_tok, izl = [], []
    for i in range(N):
        s = o.logits[:, -1:].argmax(-1)
        v = s.tolist()                                                  # host ovde ceka GPU: token je stvarno stigao
        tok.batch_decode(v)
        t_tok.append(sat()); izl.append(v)
        if i + 1 < N:
            o = m(input_ids=s, cache=o.cache, use_cache=True)
    return t0, (t1 - t0) * 1e3, t_tok, izl, ids.shape


def main():
    u = torch.load(f"{D}/ulazi.pt", weights_only=True)
    modeli = {}
    for d, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        if PROBA:
            m = ucitaj(True)[0]; f = m.model.rotary_emb.inv_freq.clone(); m = m.to(dt); m.model.rotary_emb.inv_freq = f
        else:
            m = transformers.AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=dt).eval()
        modeli[d] = m.to(DEV)
    tok = LazniTokenizer() if PROBA else transformers.AutoTokenizer.from_pretrained(REPO, revision=REV)
    rez = dict(torch=torch.__version__, transformers=transformers.__version__, uredjaj=DEV if PROBA else torch.cuda.get_device_name(0),
               S=S, N=N, rundi=RUNDI, rezim="eager", kvalitet={d: kvalitet(m, d, u) for d, m in modeli.items()}, sirovo={}, sazetak={})

    tekstovi = tok.batch_decode(u["prozori"][:max(BATCH), :300].tolist())
    var = {f"{d} B{B}": (m, tekstovi[:B], B) for B in BATCH for d, m in modeli.items()}
    for k, (m, t, B) in var.items():                                    # warmup, odvojeno od merenja
        t0, _, tt, _, ob = generisi(m, tok, t)
        if tuple(ob) != (B, S):
            raise SystemExit(f"ulaz je {tuple(ob)}, trazeno {(B, S)}")
        z = zahtev(t0, tt)
        print(f"prvi zahtev {k}: TTFT {z['ttft']:.1f} ms, E2E {z['e2e']:.1f} ms (ne ulazi u rezultat)")
        generisi(m, tok, t)

    zah, tokm, prvi = {k: [] for k in var}, {k: [] for k in var}, {}
    uzorci, slot = [], []
    for r in range(RUNDI):
        smp = bench.NvsmiSampler() if r % 2 == 0 else None              # takt se uzorkuje u svakoj drugoj rundi
        if smp: smp.__enter__()
        for k in (list(var) if r // 2 % 2 == 0 else list(var)[::-1]):
            m, t, B = var[k]
            t0, tm, tt, izl, _ = generisi(m, tok, t)
            zah[k].append(dict(zahtev(t0, tt), uz_uzorkovanje=bool(smp))); tokm[k].append(tm)
            slot += [(k + " prefill", t0, tt[0]), (k + " decode", tt[0], tt[-1])]
            if prvi.setdefault(k, izl) != izl:
                print(f"⚠️ {k}: greedy tokeni se razlikuju izmedju ponavljanja")
        if smp: smp.__exit__(); uzorci += smp.samples
    st = bench.split_by_variant(uzorci, slot)

    print(f"\n{rez['uredjaj']}, eager, ulaz {S} tokena, izlaz {N}, zahteva po varijanti {RUNDI}; p50 / p90")
    print(f"{'':9s}{'TTFT ms':>18s}{'ITL ms':>18s}{'E2E ms':>20s}{'decode tok/s':>14s}{'izlaz tok/s':>13s}   takt prefill / decode")
    for k, (_, _, B) in var.items():
        z = rez["sazetak"][k] = zbirno(zah[k], B, S)
        q = [bench.state_summary(st.get(f"{k} {f}", [])) for f in ("prefill", "decode")]
        z.update(tokenizacija_ms=statistics.median(tokm[k]), stanje_prefill=q[0], stanje_decode=q[1])
        p = lambda x: f"{z[x]['median']:.1f} / {z[x]['p90']:.1f}"
        print(f"{k:9s}{p('ttft'):>18s}{p('itl'):>18s}{p('e2e'):>20s}{z['decode_tok_s']:14.1f}{z['izlaz_tok_s']:13.1f}   "
              + " / ".join(f"{x['sm_mhz'][1]:.0f} MHz {x['power_w'][1]:.0f} W (n={x['n']})" if x else "n/a" for x in q))
    print("\nkontrole:")
    for k in var:
        sa, bez = ([x for z in zah[k] if z["uz_uzorkovanje"] is b for x in z["itl"]] for b in (True, False))
        poc = statistics.median(x for z in zah[k] for x in z["itl"][:8]); kraj = statistics.median(x for z in zah[k] for x in z["itl"][-8:])
        rez["sazetak"][k].update(itl_sa_uzorkovanjem=statistics.median(sa), itl_bez=statistics.median(bez), itl_prvih8=poc, itl_poslednjih8=kraj)
        print(f"  {k}: tokenizacija {rez['sazetak'][k]['tokenizacija_ms']:.2f} ms | ITL uz merenje takta {statistics.median(sa):.2f}, bez njega {statistics.median(bez):.2f} ms"
              f" | prvih 8 razmaka {poc:.2f}, poslednjih 8 {kraj:.2f} ms")
    rez["sirovo"] = zah
    with open("o1_cilj_proba.json" if PROBA else "o1_cilj.json", "w") as f:
        json.dump(rez, f)


main()
