"""Proveri referencu i zapisi njene otiske (SHA-256) u otisci.json. Nista ne brise i ne menja postojece fajlove.

  python zakljucaj.py            prvi put: provera + upis otisaka;  sledeci put: poredjenje sa zapisanim
"""
import glob, hashlib, json, math, os, sys
import torch
from metrika import perplexity

D = sys.argv[1] if len(sys.argv) > 1 else "referenca"
FAJLOVI = ("ulazi.pt", "golden.pt", "nll.pt", "meta.json")
lose = []


def proveri(uslov, tekst):
    print("[OK ]" if uslov else "[PAD]", tekst)
    if not uslov:
        lose.append(tekst)


def isto(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(isto(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(isto(x, y) for x, y in zip(a, b))
    return a == b


def sha(f):
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


fale = [f for f in FAJLOVI if not os.path.exists(f"{D}/{f}")]
if fale:
    raise SystemExit(f"[PAD] u {D}/ fale: {fale}")
u, g, nll = (torch.load(f"{D}/{f}", weights_only=True) for f in FAJLOVI[:3])
meta = json.load(open(f"{D}/meta.json"))
proveri(u["golden"].shape == (1, meta["s_golden"]) and u["prozori"].shape == (meta["n_ppl"], meta["s_ppl"]), "oblici ulaza")
proveri(nll.shape == (meta["n_ppl"], meta["s_ppl"] - 1) and nll.dtype == torch.float64, "oblik i dtype NLL-a")
proveri(all(x.isfinite().all() for x in g["slojevi"] + [g["logiti"], nll]), f"konacno; slojeva {len(g['slojevi'])}")
proveri(math.isclose(perplexity([nll]), meta["perplexity"], rel_tol=1e-12), f"nll.pt daje perplexity iz meta.json ({meta['perplexity']:.6f})")
print(f"      golden ulaz: {u['golden'].numel()} tokena, a storage na disku drzi {u['golden'].untyped_storage().nbytes() // 8}")

for f in sorted(glob.glob(f"{D}/* (*).*")):
    ime = os.path.basename(f)
    izvor = f"{D}/{ime[:ime.rindex(' (')]}{os.path.splitext(ime)[1]}"
    ucitaj = (lambda p: json.load(open(p))) if f.endswith(".json") else (lambda p: torch.load(p, weights_only=True))
    if os.path.exists(izvor):
        proveri(isto(ucitaj(f), ucitaj(izvor)), f"kopija '{ime}' ima isti sadrzaj kao {os.path.basename(izvor)}")
    else:
        proveri(False, f"'{ime}' nema original")

otisci = {f: sha(f"{D}/{f}") for f in FAJLOVI}
if os.path.exists(f"{D}/otisci.json"):
    proveri(json.load(open(f"{D}/otisci.json")) == otisci, "otisci isti kao zapisani")
elif not lose:
    json.dump(otisci, open(f"{D}/otisci.json", "w"), indent=1)
    print("otisci zapisani u otisci.json")
print(json.dumps(otisci, indent=1))
print("\nREFERENCA U REDU" if not lose else f"\nNIJE U REDU: {len(lose)}")
sys.exit(bool(lose))
