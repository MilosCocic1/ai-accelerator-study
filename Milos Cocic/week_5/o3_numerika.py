"""Oblast 3: T4 (FP32 i FP16) naspram golden reference. Tolerancije su zapisane PRE merenja.

  python o3_numerika.py            T4, prave tezine  -> o3_rezultati.json
  python o3_numerika.py --proba    provera koda na CPU-u, nasumicne tezine
"""
import json, math, sys
import torch
from metrika import nll_po_tokenu, perplexity
from metrike_t import mere
from referenca import REPO, REV, slojevi, ucitaj

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu koda: --proba)")
DEV = "cpu" if PROBA else "cuda"
# FP32: ~10x najveca razlika rucno<->golden (1.8e-6). FP16: ista razlika x 2^13 (odnos u), pa x2 rezerve.
TOL = dict(fp32=dict(sloj=2e-5, ppl=1e-5), fp16=dict(sloj=3e-2, ppl=5e-3))
TOL["fp16_half"] = TOL["fp16"]


def tezine(m):
    """Sta FP16 uradi BF16 tezinama: kolicine koje postanu 0, subnormalne ili promenjene."""
    n = nula = sub = prom = 0
    for p in m.parameters():
        w = p.detach().float().cpu(); h = w.half()
        n += w.numel(); nula += ((w != 0) & (h == 0)).sum().item()
        sub += ((h != 0) & (h.abs() < 2**-14)).sum().item(); prom += (h.float() != w).sum().item()
    print(f"tezine FP32 -> FP16: od {n}: postale 0: {nula}, subnormalne: {sub}, promenjene: {prom}")
    return dict(n=n, nula=nula, subnormalne=sub, promenjene=prom)


@torch.no_grad()
def main():
    folder = "referenca_proba" if PROBA else "referenca"
    u = torch.load(f"{folder}/ulazi.pt", weights_only=True)
    G = torch.load(f"{folder}/golden.pt", weights_only=True)
    nll_ref = torch.load(f"{folder}/nll.pt", weights_only=True)
    n_p = 2 if PROBA else len(nll_ref)
    w, nll_ref = u["prozori"][:n_p], nll_ref[:n_p]
    if PROBA:
        m = ucitaj(True)[0]
    else:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32).eval()
    rez = dict(tezine=tezine(m), tol=TOL)
    h = G["slojevi"]
    rot = m.model.rotary_emb
    freq32 = rot.inv_freq.clone()
    # fp16       = kao from_pretrained(dtype=float16): tezine FP16, RoPE frekvencije ostaju FP32
    # fp16_half  = kao model.half(): i frekvencije postanu FP16
    for ime, dt in (("fp32", torch.float32), ("fp16", torch.float16), ("fp16_half", torch.float16)):
        m = m.to(DEV, dt)
        rot.inv_freq = freq32.to(DEV, torch.float16 if ime == "fp16_half" else torch.float32)
        ids = u["golden"].to(DEV)
        hh, z = slojevi(m, ids)
        nako = [mere(a, b) for a, b in zip(hh, h)]
        x0 = h[0].to(DEV, dt)
        poz = m.model.rotary_emb(x0, torch.arange(ids.shape[1], device=DEV)[None])
        lok = []                                                            # tacan ulaz u SVAKI sloj: samo greska tog sloja
        for i, s in enumerate(m.model.layers):
            y = s(h[i].to(DEV, dt), position_embeddings=poz)
            lok.append(mere(y[0] if isinstance(y, tuple) else y, h[i + 1])["rel"])
        lg = G["logiti"]
        nll, top = [], []
        for x in w:
            zz = m(input_ids=x[None].to(DEV), use_cache=False).logits
            nll.append(nll_po_tokenu(zz, x[None].to(DEV)).cpu())
            top.append(zz[0].topk(5).indices.cpu())
        nll, top = torch.cat(nll), torch.cat(top)
        if ime == "fp32":
            top_fp32 = top                                                  # zamena za referencu, tek kad FP32 prodje
        slaganje = dict(top1=(top[:, 0] == top_fp32[:, 0]).double().mean().item(),
                        top5=(top == top_fp32[:, :1]).any(1).double().mean().item())
        p, pr = perplexity([nll]), perplexity([nll_ref])
        d = nll - nll_ref
        r = dict(slojevi=nako, lokalno=lok, logiti=mere(z[:, -lg.shape[1]:], lg), ppl=p, ppl_ref=pr, max_dnll=d.abs().max().item(),
                 srednji_dnll=d.mean().item(), std_dnll=d.std().item(), max_h=[a.abs().max().item() for a in hh], slaganje=slaganje,
                 konacno=all(a.isfinite().all().item() for a in hh + [z]))
        rez[ime] = r
        print(f"\n=== {ime} | konacno {r['konacno']}")
        print("sloj   max|h|   rel (nakupljeno)  rel (samo taj sloj)  najgori token  kanal med  kanal max    1-PCC")
        for i, a in enumerate(nako):
            print(f"{i:4d} {r['max_h'][i]:8.1f} {a['rel']:17.1e} {lok[i - 1] if i else 0:20.1e} {a['rel_token']:14.1e} {a['kanal_med']:10.1e} {a['kanal_max']:10.1e} {abs(1 - a['pcc']):8.1e}")
        print(f"logiti: rel {r['logiti']['rel']:.1e}, 1-PCC {abs(1 - r['logiti']['pcc']):.1e}")
        print(f"perplexity {p:.6f}, referenca {pr:.6f}, relativno {p / pr - 1:+.2e} | razlika NLL: max {r['max_dnll']:.1e}, srednja {r['srednji_dnll']:+.1e}, std {r['std_dnll']:.1e}")
        print(f"slaganje tokena sa FP32 na istom uredjaju: top-1 {slaganje['top1']:.2%}, FP32 izbor u top-5 {slaganje['top5']:.2%}")
        najv = max(a["rel"] for a in nako[1:])
        r["prolaz"] = r["konacno"] and najv <= TOL[ime]["sloj"] and abs(p / pr - 1) <= TOL[ime]["ppl"]
        print(f"tolerancija po sloju {TOL[ime]['sloj']:.0e} (izmereno {najv:.1e}), perplexity {TOL[ime]['ppl']:.0e} -> {'PROLAZ' if r['prolaz'] else 'PAD'}")
    if not PROBA:
        json.dump(rez, open("o3_rezultati.json", "w"), indent=1)


main()
