"""Alati za host stranu: snimanje i ponavljanje istih operatora, i uzorkovanje steka iz samog procesa."""
import collections, os, signal, time
import torch
from torch.utils._python_dispatch import TorchDispatchMode

POGLED = {"view", "t", "_unsafe_view", "transpose", "slice", "select", "unsqueeze", "expand", "reshape", "alias", "detach"}


class Snimi(TorchDispatchMode):
    """Pamti svaki operator sa argumentima, redom kojim ga dispatcher dobija."""
    def __init__(self):
        super().__init__(); self.niz = []
    def __torch_dispatch__(self, f, t, a=(), k=None):
        self.niz.append((f, a, k or {}))
        return f(*a, **(k or {}))


def ime(f):
    return f._overloadpacket.__name__


def ponovi(niz):
    """Isti operatori nad istim tenzorima, bez koda biblioteke. Vraca izlaz poslednjeg."""
    z = None
    for f, a, k in niz:
        z = f(*a, **k)
    return z


def deo_modela(stek):
    """stek: [(fajl, funkcija)] od lista ka korenu -> najuzi prepoznat deo modela."""
    for fajl, fn in stek:
        if "RMSNorm" in fn: return "RMSNorm"
        if "apply_rotary" in fn or "rotate_half" in fn or "RotaryEmbedding" in fn: return "RoPE"
        if fajl.endswith("cache_utils.py"): return "KV kes"
        if fajl.endswith("masking_utils.py"): return "maska"
        if "MLP" in fn: return "MLP"
        if "Attention" in fn: return "attention (q, k, v, o, SDPA)"
    return "ostalo (omotaci modela i slojeva)"


class Uzorkuj:
    """Samo GRUBA slika. Signal se obradi tek pri sledecem Python pozivu: vreme za a * b (BINARY_OP) predje na SLEDECU funkciju
    (test_host.py), a za torch.mul(a, b) ostane gde treba. Za zakljucke koristiti uklanjanje, ne ove procente."""
    def __init__(self, period_s=0.0017):
        self.p, self.deo, self.list, self.ukljuceno = period_s, collections.Counter(), collections.Counter(), False
    def _prekid(self, _, fr):
        if not self.ukljuceno: return
        s = []
        while fr is not None:
            s.append((fr.f_code.co_filename, fr.f_code.co_qualname)); fr = fr.f_back
        self.deo[deo_modela(s)] += 1
        self.list["/".join(s[0][0].split(os.sep)[-2:]) + " : " + s[0][1]] += 1
    def __enter__(self):
        self.stari = signal.signal(signal.SIGALRM, self._prekid); signal.setitimer(signal.ITIMER_REAL, self.p, self.p); return self
    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, self.stari)
