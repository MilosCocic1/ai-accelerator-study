"""Jedina izmena Nedelje 7: RMSNorm u jednom kernelu, sa prekidacem. Podrazumevano je STARA verzija.

  import norma
  norma.postavi("fused")          ukljuci za ceo proces
  norma.postavi("original")       vrati tacno onu funkciju iz biblioteke
  with norma.verzija("fused"):    ukljuci samo u bloku; vraca se i posle greske

Menja se klasa LlamaRMSNorm, pa vazi za svih 61 normi i za vec ucitan model. Tezine, eps i dtype se ne diraju.
"""
from contextlib import contextmanager
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm

ORIGINAL = LlamaRMSNorm.forward


def fused(self, hidden_states):
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.weight, self.variance_epsilon)


VERZIJE = {"original": ORIGINAL, "fused": fused}


def postavi(ime):
    if LlamaRMSNorm.forward is not VERZIJE[ime]:             # bez nepotrebne izmene klase: svaka ponisti Python kes pretrage atributa
        LlamaRMSNorm.forward = VERZIJE[ime]


def trenutna():
    return next(k for k, f in VERZIJE.items() if f is LlamaRMSNorm.forward)


@contextmanager
def verzija(ime):
    pre = trenutna()
    postavi(ime)
    try:
        yield
    finally:
        postavi(pre)
