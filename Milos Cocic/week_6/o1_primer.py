"""Oblast 1, primer na CPU-u: (1) metrike iz vremenskih oznaka, (2) zasto perplexity mora i kroz decode put.

Mala NASUMICNA verzija modela: brojevi proveravaju postupak, ne model.   python o1_primer.py
"""
import torch
from cilj import zahtev
from metrike_t import mere
from referenca import ucitaj

z = zahtev(0.0, [0.050, 0.060, 0.072, 0.080])                          # izmisljene oznake, u sekundama
print(f"1) TTFT {z['ttft']:.0f} ms | ITL {[round(x) for x in z['itl']]} ms | E2E {z['e2e']:.0f} ms = TTFT + {sum(z['itl']):.0f}")
print(f"   E2E / 4 = {z['e2e'] / 4:.0f} ms po tokenu, a ITL prosek = {sum(z['itl']) / 3:.0f} ms: prefill ne sme u ITL\n")

m, ids = ucitaj(True)
x = ids[None, :96]
P = 64


@torch.no_grad()
def decode(pomeraj):
    o = m(input_ids=x[:, :P], use_cache=True, logits_to_keep=1)
    izl = [o.logits[:, -1]]
    for t in range(P, 95):
        o = m(input_ids=x[:, t:t + 1], cache=o.cache, use_cache=True, position_ids=torch.tensor([[t + pomeraj]]))
        izl.append(o.logits[:, -1])
    return torch.stack(izl, 1)


with torch.no_grad():
    ceo = m(input_ids=x, use_cache=False).logits
    opet = m(input_ids=x, use_cache=False).logits
print("2) namerna greska: u decode-u je pozicija tokena pomerena za 1")
print(f"   provera samo kroz prefill:          razlika {mere(opet, ceo)['rel']:.1e}   <- decode kod se i ne izvrsi")
for p, ime in ((0, "ispravan decode"), (-1, "pomerena pozicija")):
    print(f"   provera kroz decode, {ime:18s} {mere(decode(p), ceo[:, P - 1:95])['rel']:.1e}")
