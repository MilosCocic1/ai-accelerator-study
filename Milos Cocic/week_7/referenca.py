"""Oblast 1: golden referenca. CPU, FP32, zakucan model i tekst. Pise folder referenca/.

  ulazi.pt    token id-jevi: golden prozor (1 x 256) i 40 prozora za perplexity (40 x 512)
  golden.pt   embedding + izlaz svakog sloja za golden prozor, logiti poslednjih 32 mesta
  nll.pt      NLL svakog tokena, po prozoru (FP64)
  meta.json   verzije, revizije, broj niti, perplexity, ponovljivost, razlika FP32 <-> FP64

Proba bez mreze i bez pravih tezina:  python referenca.py --proba
"""
import argparse, hashlib, json, math, os, platform, time, types
import torch, transformers
from metrika import nll_po_tokenu, perplexity, prozori

REPO, REV = "HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA, DATA_CFG, DATA_REV = "Salesforce/wikitext", "wikitext-2-raw-v1", "b08601e04326c79dfdd32d625aee71d232d685c3"
SHA_TEKSTA = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
S_GOLDEN, S_PPL, N_PPL, N_LOGIT = 256, 512, 40, 32


def ucitaj(proba):
    if not proba:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
        tekst = "\n\n".join(load_dataset(DATA, DATA_CFG, split="test", revision=DATA_REV)["text"])
        if hashlib.sha256(tekst.encode()).hexdigest() != SHA_TEKSTA:
            raise ValueError("tekst nije isti kao zakucani")
        ids = AutoTokenizer.from_pretrained(REPO, revision=REV)(tekst, return_tensors="pt", verbose=False).input_ids[0]
        return m.eval(), ids
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    c = LlamaConfig(vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=3, num_attention_heads=9,
                    num_key_value_heads=3, rms_norm_eps=1e-5, tie_word_embeddings=True, rope_theta=100000.0,
                    max_position_embeddings=8192)
    return LlamaForCausalLM(c).eval(), torch.randint(0, 49152, (25_000,))


@torch.no_grad()
def slojevi(m, ids):
    """Izlaz embedding-a i svakog dekoder sloja (PRE zavrsne norme), i logiti. Hvataju se hook-ovima."""
    h, kuke = [], []
    kuke.append(m.model.embed_tokens.register_forward_hook(lambda _m, _i, o: h.append(o.clone())))
    for s in m.model.layers:
        kuke.append(s.register_forward_hook(lambda _m, _i, o: h.append((o[0] if isinstance(o, tuple) else o).clone())))
    try:
        z = m(input_ids=ids, use_cache=False).logits
    finally:
        for k in kuke:
            k.remove()
    return h, z


def u_fp64(m):
    """Isti model u FP64. Biblioteka u RMSNorm i RoPE izricito racuna u FP32, pa i to menjamo (samo u ovoj instanci)."""
    m = m.double()
    def norma(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))
    for mod in m.modules():
        if type(mod).__name__ == "LlamaRMSNorm":
            mod.forward = types.MethodType(norma, mod)
    c = m.config
    d = c.hidden_size // c.num_attention_heads
    f = c.rope_parameters["rope_theta"] ** -(torch.arange(0, d, 2, dtype=torch.float64) / d)
    def rope(self, x, position_ids):
        u = position_ids[..., None].double() * f
        u = torch.cat((u, u), -1)
        return u.cos(), u.sin()
    m.model.rotary_emb.forward = types.MethodType(rope, m.model.rotary_emb)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proba", action="store_true")
    p.add_argument("--izlaz", default=None)
    p.add_argument("--ponovo", action="store_true", help="dozvoli upis preko postojece reference")
    a = p.parse_args()
    izlaz = a.izlaz or ("referenca_proba" if a.proba else "referenca")
    if os.path.exists(f"{izlaz}/meta.json") and not (a.ponovo or a.proba):
        raise SystemExit(f"{izlaz}/ vec postoji. Golden se ne prepisuje slucajno; ako to zelis: --ponovo")
    os.makedirs(izlaz, exist_ok=True)

    m, ids = ucitaj(a.proba)
    poc = prozori(len(ids), S_PPL, N_PPL)
    g = ids[None, :S_GOLDEN].clone()                # bez clone() torch.save snimi ceo storage, tj. svih ~305k tokena
    w = torch.stack([ids[i:i + S_PPL] for i in poc])
    print(f"tokena u tekstu {len(ids)}, prozora {len(poc)} x {S_PPL}, CPU niti {torch.get_num_threads()}")

    h, z = slojevi(m, g)
    h2, z2 = slojevi(m, g)
    isto = torch.equal(z, z2) and all(torch.equal(x, y) for x, y in zip(h, h2))
    konacno = all(x.isfinite().all().item() for x in h + [z])
    print(f"slojeva uhvaceno {len(h)} (embedding + {len(h) - 1}), konacno {konacno}, drugi prolaz bit-identican {isto}")

    t = time.perf_counter()
    with torch.no_grad():
        nll = torch.cat([nll_po_tokenu(m(input_ids=x[None], use_cache=False).logits, x[None]) for x in w])
    ppl = perplexity([nll])
    print(f"perplexity {ppl:.6f} na {nll.numel()} predvidjanja ({time.perf_counter() - t:.0f} s); "
          f"po prozoru: min {math.exp(nll.mean(1).min()):.2f}, max {math.exp(nll.mean(1).max()):.2f}")

    torch.save(dict(golden=g, prozori=w, poceci=poc), f"{izlaz}/ulazi.pt")
    torch.save(dict(slojevi=h, logiti=z[:, -N_LOGIT:].clone()), f"{izlaz}/golden.pt")
    torch.save(nll, f"{izlaz}/nll.pt")

    nll_g = nll_po_tokenu(z, g)
    h64, z64 = slojevi(u_fp64(m), g)
    rel = [((x.double() - y).norm() / y.norm()).item() for x, y in zip(h, h64)]
    d_nll = (nll_g - nll_po_tokenu(z64, g)).abs().max().item()
    print(f"FP32 naspram FP64, ||razlika||/||FP64||: posle sloja 1 {rel[1]:.1e}, posle poslednjeg {rel[-1]:.1e}; "
          f"max |razlika NLL| {d_nll:.1e}")

    meta = dict(proba=a.proba, model=REPO, revision=REV, data=DATA, data_revision=DATA_REV, dtype="float32", uredjaj="cpu",
                attn=m.config._attn_implementation, python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, cpu_niti=torch.get_num_threads(), tokena=len(ids),
                s_golden=S_GOLDEN, s_ppl=S_PPL, n_ppl=N_PPL, perplexity=ppl, konacno=konacno, bit_identicno=isto,
                rel_fp32_fp64_po_sloju=rel, max_razlika_nll_fp32_fp64=d_nll)
    with open(f"{izlaz}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    if not konacno:
        raise SystemExit("NaN/Inf u referenci")
    print("zapisano u", izlaz + "/:", {x: f"{os.path.getsize(f'{izlaz}/{x}') / 1e6:.1f} MB" for x in sorted(os.listdir(izlaz))})


if __name__ == "__main__":
    main()
