"""Ciljne metrike iz vremenskih oznaka zahteva. Cist Python, bez modela i GPU-a (test_cilj.py).

  t0      zahtev stigao (tekst na hostu)
  t_tok   t_tok[i] = trenutak kad je token i stigao na host kao broj (posle .tolist())

  TTFT = t_tok[0] - t0
  ITL  = t_tok[i] - t_tok[i-1],  i >= 1        (N tokena -> N-1 razmaka; prefill NE ulazi)
  E2E  = t_tok[-1] - t0 = TTFT + zbir razmaka
"""
from bench import summarize


def zahtev(t0, t_tok):
    """Jedan zahtev (ili jedan batch, ciji redovi idu zajedno). Sekunde -> ms."""
    if len(t_tok) < 2:
        raise ValueError("ITL trazi bar 2 tokena")
    if t_tok[0] < t0 or any(b < a for a, b in zip(t_tok, t_tok[1:])):
        raise ValueError("vremenske oznake nisu rastuce")
    return dict(ttft=(t_tok[0] - t0) * 1e3, itl=[(b - a) * 1e3 for a, b in zip(t_tok, t_tok[1:])], e2e=(t_tok[-1] - t0) * 1e3)


def zbirno(zahtevi, B, S):
    """Sazetak vise zahteva iste varijante. Tri protoka su ODVOJENA: ulazni, izlazni i izlazni sa prefill-om."""
    itl = [x for z in zahtevi for x in z["itl"]]
    n_tok = sum(len(z["itl"]) + 1 for z in zahtevi)
    return dict(n=len(zahtevi), B=B, S=S,
                ttft=summarize([z["ttft"] for z in zahtevi]), itl=summarize(itl), e2e=summarize([z["e2e"] for z in zahtevi]),
                ulaz_tok_s=1e3 * B * S * len(zahtevi) / sum(z["ttft"] for z in zahtevi),
                decode_tok_s=1e3 * B * len(itl) / sum(itl),
                izlaz_tok_s=1e3 * B * n_tok / sum(z["e2e"] for z in zahtevi))
