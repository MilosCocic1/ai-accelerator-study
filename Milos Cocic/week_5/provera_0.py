"""Nedelja 5, korak 0: da li zakucani checkpoint moze da se preuzme, ucita i jednom pokrene.

Samo ispravnost, bez merenja brzine. Faze su odvojene da se vidi GDE puca:
okruzenje -> preuzimanje -> ucitavanje -> FP32 forward -> podaci za perplexity.
Lokalna proba bez mreze:  python provera_0.py --model <folder> --bez-podataka
"""
import argparse, collections, glob, hashlib, json, os, platform, sys, time, traceback

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SHA_TEZINA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
DATA, DATA_CFG = "Salesforce/wikitext", "wikitext-2-raw-v1"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
SHA_TEKSTA = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
PARAM_OCEKIVANO = 134_515_008          # izracunato iz config.json (nasumicna verzija iste arhitekture)

p = argparse.ArgumentParser()
p.add_argument("--model", help="lokalni folder umesto preuzimanja")
p.add_argument("--bez-podataka", action="store_true")
p.add_argument("--bez-gpu", action="store_true", help="ne prijavljuj pad ako nema GPU-a")
a = p.parse_args()
izv, ok = {}, True


def faza(ime, fn):
    """Pokrene fazu, ispise ishod i nastavi; vrati rezultat ili None ako je faza pala."""
    global ok
    t = time.perf_counter()
    try:
        r = fn()
        print(f"[OK ] {ime} ({time.perf_counter() - t:.1f} s)")
        return r
    except Exception as e:
        ok = False
        print(f"[PAD] {ime}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)


def okruzenje():
    # verzije se citaju iz metapodataka: paket koji fali se ZABELEZI, a ne sakrije ostatak provere
    from importlib.metadata import PackageNotFoundError, version
    def v(ime):
        try:
            return version(ime)
        except PackageNotFoundError:
            return None
    izv["okruzenje"] = dict(python=platform.python_version(),
                            **{k: v(k) for k in ("torch", "transformers", "triton", "datasets", "tokenizers", "numpy")})
    print(json.dumps(izv["okruzenje"]))
    if izv["okruzenje"]["triton"] is None:
        print("⚠️ nema triton paketa: model radi i bez njega, ali torch.compile na GPU-u (Oblast 5) ga trazi")


def gpu():
    import torch
    if not torch.cuda.is_available():
        if a.bez_gpu:
            print("⚠️ nema CUDA uređaja (dozvoljeno sa --bez-gpu)")
            return
        raise RuntimeError("nema CUDA uređaja: Runtime -> Change runtime type -> T4 GPU")
    x = torch.randn(64, 64, device="cuda")
    assert (x @ x).isfinite().all()                       # uredjaj stvarno racuna, ne samo da je vidljiv
    izv["gpu"] = dict(ime=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                      cc=".".join(map(str, torch.cuda.get_device_capability(0))))
    print(json.dumps(izv["gpu"]))


def preuzmi():
    if a.model:
        d = a.model
    else:
        from huggingface_hub import snapshot_download
        d = snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    h = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(f, "rb") as fh:
            h[os.path.basename(f)] = hashlib.file_digest(fh, "sha256").hexdigest()
    if not h:
        raise FileNotFoundError("nema .safetensors fajla")
    izv["model"] = dict(repo=a.model or REPO, revision=None if a.model else REV, sha256=h)
    print(json.dumps(h))
    if not a.model and h != {"model.safetensors": SHA_TEZINA}:
        raise ValueError("SHA-256 tezina se ne slaze sa zakucanim")
    return d


def ucitaj(d):
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    tip, maks = collections.Counter(), 0.0
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                t = s.get_tensor(k)
                if not t.isfinite().all():
                    raise ValueError(f"NaN/Inf u tezinama: {k}")
                tip[str(t.dtype)] += t.numel()
                maks = max(maks, t.abs().max().item())
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    n = sum(x.numel() for x in m.parameters())
    izv["tezine"] = dict(dtype_na_disku=dict(tip), max_abs=maks, parametara=n, rope=m.config.rope_parameters,
                         attn=m.config._attn_implementation)
    print(json.dumps(izv["tezine"]))
    if not a.model and n != PARAM_OCEKIVANO:
        raise ValueError(f"parametara {n}, ocekivano {PARAM_OCEKIVANO}")
    return m


def forward(d, m):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.model:
        ids = torch.arange(1, 9)[None]
        tok = None
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(d)
        ids = tok("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        izl = m.to(dev)(input_ids=ids.to(dev), use_cache=False).logits
        kraj = izl[0, -1].float().cpu()
    if not izl.isfinite().all():
        raise ValueError("NaN/Inf u logitima")
    top = kraj.topk(5).indices.tolist()
    izv["forward"] = dict(uredjaj=dev, ulaz=ids.tolist(), oblik=list(izl.shape), top5=top,
                          top5_tekst=[tok.decode([i]) for i in top] if tok else None)
    if dev == "cuda":
        izv["forward"]["max_mem_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(json.dumps(izv["forward"], ensure_ascii=False))


def podaci():
    import datasets
    from datasets import load_dataset
    ds = load_dataset(DATA, DATA_CFG, split="test", revision=DATA_REV)
    tekst = "\n\n".join(ds["text"])
    izv["podaci"] = dict(repo=DATA, config=DATA_CFG, split="test", datasets=datasets.__version__, revision=DATA_REV, redova=len(ds),
                         sha256_teksta=hashlib.sha256(tekst.encode()).hexdigest())
    print(json.dumps(izv["podaci"]))
    if izv["podaci"]["sha256_teksta"] != SHA_TEKSTA:
        raise ValueError("SHA-256 teksta se ne slaze sa zakucanim")


faza("okruženje", okruzenje)
faza("GPU", gpu)
d = faza("preuzimanje", preuzmi)
m = faza("učitavanje", lambda: ucitaj(d)) if d else None
if m is not None:
    faza("FP32 forward", lambda: forward(d, m))
if not a.bez_podataka:
    faza("podaci (WikiText-2)", podaci)
izv["sve_proslo"] = ok
with open("provera_0.json", "w") as f:
    json.dump(izv, f, indent=1, ensure_ascii=False)
print("\nSVE PROŠLO" if ok else "\nNEŠTO JE PALO, vidi [PAD] iznad", "| zapisano u provera_0.json")
sys.exit(0 if ok else 1)
