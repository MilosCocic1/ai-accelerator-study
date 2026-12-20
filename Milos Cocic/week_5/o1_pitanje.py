"""Pitanje 1: greska koja je ZAJEDNICKA referenci i implementaciji (rope_theta 10 000 umesto 100 000).

Za obe vrednosti: CPU i GPU dobiju ISTI model. Cuva se samo ispis; folder referenca/ se ne menja.
  python o1_pitanje.py            prave tezine (treba GPU)
  python o1_pitanje.py --proba    mala nasumicna verzija na CPU-u; umesto GPU-a druga implementacija attention-a
"""
import sys
import torch
from metrika import nll_po_tokenu, perplexity
from referenca import REPO, REV, slojevi

PROBA = "--proba" in sys.argv
if not PROBA and not torch.cuda.is_available():
    raise SystemExit("⚠️ nema CUDA uređaja: preskočeno (za probu: --proba)")


def model(theta, attn="sdpa"):
    if PROBA:
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        c = LlamaConfig(vocab_size=1000, hidden_size=576, intermediate_size=1536, num_hidden_layers=3, num_attention_heads=9,
                        num_key_value_heads=3, rms_norm_eps=1e-5, rope_theta=theta, attn_implementation=attn)
        return LlamaForCausalLM(c).eval()
    from transformers import AutoConfig, AutoModelForCausalLM
    c = AutoConfig.from_pretrained(REPO, revision=REV)
    c.rope_parameters = {**c.rope_parameters, "rope_theta": theta}
    return AutoModelForCausalLM.from_pretrained(REPO, revision=REV, config=c, dtype=torch.float32).eval()


def theta_iz_modela(m):                                   # sta model STVARNO koristi, a ne sta pise u config-u
    f = m.model.rotary_emb.inv_freq.double().cpu()
    return (1 / f[1]).item() ** len(f)                    # f[1] = theta^(-2/d), len(f) = d/2


@torch.no_grad()
def ppl(m, w):
    return perplexity([nll_po_tokenu(m(input_ids=x[None].to(m.device), use_cache=False).logits, x[None].to(m.device)).cpu() for x in w])


rel = lambda a, b: ((a.double().cpu() - b.double().cpu()).norm() / b.double().cpu().norm()).item()
if PROBA:
    g = torch.randint(0, 1000, (1, 256), generator=torch.Generator().manual_seed(0)); w = g
else:
    u = torch.load("referenca/ulazi.pt", weights_only=True); g, w = u["golden"], u["prozori"]

izlaz = {}
for theta in (100_000.0, 10_000.0):
    cpu = model(theta)
    h1, z1 = slojevi(cpu, g)
    p1 = ppl(cpu, w[:4])                                  # na CPU-u samo 4 prozora, da ne traje dugo
    t = theta_iz_modela(cpu)
    impl = model(theta, "eager") if PROBA else cpu.cuda()
    h2, z2 = slojevi(impl, g.to(impl.device))
    p2, p2_sve = ppl(impl, w[:4]), ppl(impl, w)
    izlaz[theta] = h1
    print(f"rope_theta {theta:>8.0f} (iz inv_freq: {t:.0f}) | referenca ↔ impl: max rel. razlika po sloju {max(map(rel, h2, h1)):.1e}"
          f" | perplexity {p1:.4f} ↔ {p2:.4f} (isti prozori), svi prozori {p2_sve:.4f}")
print(f"100 000 ↔ 10 000, obe na CPU-u: rel. razlika posle poslednjeg sloja {rel(izlaz[10_000.0][-1], izlaz[100_000.0][-1]):.2f}")
