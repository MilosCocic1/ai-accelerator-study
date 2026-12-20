"""Namerno pogresne norme. Test koji ih ne obori nije dobar test. Ne koriste se nigde osim u proverama."""
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm


def bez_eps(s, x): return F.rms_norm(x, (x.shape[-1],), s.weight)                              # podrazumevani eps ~1,2e-7
def bez_tezine(s, x): return F.rms_norm(x, (x.shape[-1],), None, s.variance_epsilon)
def eps_van_korena(s, x):
    f = x.float(); return (s.weight * f / (f.pow(2).mean(-1, keepdim=True).sqrt() + s.variance_epsilon)).to(x.dtype)
def oduzet_prosek(s, x): return F.layer_norm(x, (x.shape[-1],), s.weight, None, s.variance_epsilon)
def akum_fp16(s, x):                                                                            # ima smisla samo za FP16 ulaz
    return s.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.variance_epsilon))


MUTANTI = dict(bez_eps=bez_eps, bez_tezine=bez_tezine, eps_van_korena=eps_van_korena, oduzet_prosek=oduzet_prosek, akum_fp16=akum_fp16)


@contextmanager
def privremeno(f):
    pre = LlamaRMSNorm.forward
    LlamaRMSNorm.forward = f
    try: yield
    finally: LlamaRMSNorm.forward = pre
