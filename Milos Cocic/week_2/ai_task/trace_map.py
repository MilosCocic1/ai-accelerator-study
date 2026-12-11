"""AI zadatak, Nedelja 2: mapiranje  kod -> launch -> operacija na uređaju,  BEZ izmena koda.

Ideja: postojeći kod (funkciju) ne diramo. Spolja ga pokrenemo pod torch.profiler-om,
sačuvamo Chrome trace (isti format kao prof.export_chrome_trace), pa iz trace-a
automatski rekonstruišemo lanac:

    record_function oznaka -> PyTorch operator (aten::...) -> CUDA runtime poziv -> kernel / kopija na GPU-u

Veza host <-> device ide preko polja args["correlation"]: runtime poziv (npr. cudaLaunchKernel)
i kernel koji je on pokrenuo imaju isti correlation id. Operator i oznaka se nalaze po
vremenskom ugnježdavanju na istoj niti hosta.

Iz istog trace-a računamo metrike za checklistu merenja (zauzetost GPU-a, praznine,
sinhronizacije, broj launch-eva) i dajemo HIPOTEZU o režimu (overhead / GPU-bound).

Delovi:
  profile_callable(...)  - zahteva torch + CUDA (pokreće se u Colabu)
  sve ostalo             - čist Python, testirano u test_trace_map.py

Komandna linija:
  python trace_map.py trace.json
"""
from __future__ import annotations

import json
import statistics
import sys
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

# ---------------------------------------------------------------------------
# Događaji
# ---------------------------------------------------------------------------

RUNTIME_CATS = {"cuda_runtime", "cuda_driver"}
DEVICE_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
CPU_OP_CATS = {"cpu_op", "operator"}
ANNOTATION_CATS = {"user_annotation"}


@dataclass
class Event:
    name: str
    cat: str
    ts: float          # mikrosekunde
    dur: float         # mikrosekunde
    pid: object
    tid: object
    args: dict = field(default_factory=dict)

    @property
    def end(self) -> float:
        return self.ts + self.dur

    @property
    def correlation(self):
        return self.args.get("correlation")


def load_events(source) -> list[Event]:
    """Učitava Chrome trace (putanja, dict ili lista događaja). Zadržava samo 'X' (complete) događaje."""
    if isinstance(source, str):
        with open(source) as f:
            source = json.load(f)
    raw = source.get("traceEvents", []) if isinstance(source, dict) else source
    out = []
    for e in raw:
        if e.get("ph") != "X":
            continue
        out.append(Event(
            name=str(e.get("name", "")),
            cat=str(e.get("cat", "")).lower(),
            ts=float(e.get("ts", 0.0)),
            dur=float(e.get("dur", 0.0)),
            pid=e.get("pid"),
            tid=e.get("tid"),
            args=dict(e.get("args") or {}),
        ))
    return out


def is_runtime(e: Event) -> bool:
    return e.cat in RUNTIME_CATS


def is_launch(e: Event) -> bool:
    # cudaLaunchKernel, cudaLaunchKernelExC, cuLaunchKernel, cudaGraphLaunch, ...
    return is_runtime(e) and "launch" in e.name.lower()


def is_sync(e: Event) -> bool:
    # cudaStreamSynchronize, cudaDeviceSynchronize, cudaEventSynchronize, ...
    return is_runtime(e) and "synchronize" in e.name.lower()


def is_device_op(e: Event) -> bool:
    return e.cat in DEVICE_CATS


def is_kernel(e: Event) -> bool:
    return e.cat == "kernel"


def is_dtoh(e: Event) -> bool:
    return e.cat == "gpu_memcpy" and "dtoh" in e.name.lower().replace(" ", "")


def is_htod(e: Event) -> bool:
    return e.cat == "gpu_memcpy" and "htod" in e.name.lower().replace(" ", "")


def _enclosing(e: Event, candidates: Iterable[Event]) -> list[Event]:
    """Svi kandidati na istoj host niti koji vremenski obuhvataju događaj e."""
    return [c for c in candidates
            if c.pid == e.pid and c.tid == e.tid and c is not e
            and c.ts <= e.ts and e.end <= c.end]


# ---------------------------------------------------------------------------
# Mapiranje
# ---------------------------------------------------------------------------

@dataclass
class Row:
    annotation: Optional[str]   # record_function oznaka (najuža)
    top_op: Optional[str]       # najširi aten operator (ono što piše u Python kodu, npr. aten::matmul)
    leaf_op: Optional[str]      # najuži aten operator (ko je stvarno pokrenuo, npr. aten::mm)
    runtime: Optional[str]      # CUDA runtime poziv (cudaLaunchKernel, cudaMemcpyAsync, ...)
    device_op: str              # ime kernela ili kopije na GPU-u
    kind: str                   # kernel / gpu_memcpy / gpu_memset
    dur_us: float
    stream: object
    grid: object = None
    block: object = None


def build_mapping(events: list[Event]) -> list[Row]:
    runtime_by_corr = {e.correlation: e for e in events if is_runtime(e) and e.correlation is not None}
    cpu_ops = [e for e in events if e.cat in CPU_OP_CATS]
    annotations = [e for e in events if e.cat in ANNOTATION_CATS]

    rows = []
    for d in sorted((e for e in events if is_device_op(e)), key=lambda e: e.ts):
        rt = runtime_by_corr.get(d.correlation)
        ann = top = leaf = None
        if rt is not None:
            ops = _enclosing(rt, cpu_ops)
            if ops:
                leaf = min(ops, key=lambda o: o.dur).name
                top = max(ops, key=lambda o: o.dur).name
            anns = _enclosing(rt, annotations)
            if anns:
                ann = min(anns, key=lambda a: a.dur).name
        rows.append(Row(
            annotation=ann, top_op=top, leaf_op=leaf,
            runtime=rt.name if rt is not None else None,
            device_op=d.name, kind=d.cat, dur_us=d.dur,
            stream=d.args.get("stream", d.tid),
            grid=d.args.get("grid"), block=d.args.get("block"),
        ))
    return rows


# ---------------------------------------------------------------------------
# Metrike
# ---------------------------------------------------------------------------

def _union_length(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _percentile(xs: list[float], q: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


@dataclass
class Summary:
    span_us: float              # od prvog do poslednjeg relevantnog događaja (host ili device)
    gpu_busy_us: float          # unija intervala device operacija (više streamova se ne broji duplo)
    gpu_busy_frac: float
    n_kernels: int
    kernel_sum_us: float
    kernel_median_us: Optional[float]
    n_launches: int
    n_syncs: int
    n_dtoh: int
    n_htod: int
    gap_median_us: Optional[float]   # praznine između uzastopnih operacija na ISTOM streamu
    gap_p90_us: Optional[float]
    gap_max_us: Optional[float]      # najveća praznina (median sakriva retke velike praznine!)
    gap_total_us: float              # zbir svih praznina
    idle_us: float                   # prozor - zauzeto: koliko GPU ukupno čeka
    syncs_by_name: dict              # npr. {'cudaStreamSynchronize': 5, 'cudaDeviceSynchronize': 2}
    n_unmapped: int                  # device operacije bez pronađenog runtime poziva
    regime_hint: str


def summarize(events: list[Event], rows: Optional[list[Row]] = None,
              overhead_busy_max: float = 0.5, gpu_bound_busy_min: float = 0.8,
              small_kernel_us: float = 20.0) -> Summary:
    rows = build_mapping(events) if rows is None else rows
    dev = [e for e in events if is_device_op(e)]
    kernels = [e for e in dev if is_kernel(e)]
    relevant = [e for e in events if e.cat in (RUNTIME_CATS | DEVICE_CATS | CPU_OP_CATS | ANNOTATION_CATS)]
    span = (max(e.end for e in relevant) - min(e.ts for e in relevant)) if relevant else 0.0
    busy = _union_length([(e.ts, e.end) for e in dev])

    gaps = []
    by_stream: dict = {}
    for e in sorted(dev, key=lambda e: e.ts):
        by_stream.setdefault(e.args.get("stream", e.tid), []).append(e)
    for seq in by_stream.values():
        for a, b in zip(seq, seq[1:]):
            g = b.ts - a.end
            if g > 0:
                gaps.append(g)

    frac = busy / span if span > 0 else 0.0
    kmed = statistics.median([k.dur for k in kernels]) if kernels else None
    if not dev:
        hint = "nema operacija na uređaju u trace-u"
    elif frac < overhead_busy_max and (kmed is not None and kmed < small_kernel_us):
        hint = "verovatno OVERHEAD-bound: GPU uglavnom čeka host, kerneli su sitni"
    elif frac >= gpu_bound_busy_min:
        hint = "GPU-bound: kerneli dominiraju; dalje klasifikovati roofline-om (compute ili memory)"
    else:
        hint = "mešovito: delom host, delom GPU; pogledati trace i praznine"

    return Summary(
        span_us=span, gpu_busy_us=busy, gpu_busy_frac=frac,
        n_kernels=len(kernels), kernel_sum_us=sum(k.dur for k in kernels), kernel_median_us=kmed,
        n_launches=sum(1 for e in events if is_launch(e)),
        n_syncs=sum(1 for e in events if is_sync(e)),
        n_dtoh=sum(1 for e in dev if is_dtoh(e)),
        n_htod=sum(1 for e in dev if is_htod(e)),
        gap_median_us=_percentile(gaps, 0.5), gap_p90_us=_percentile(gaps, 0.9),
        gap_max_us=max(gaps) if gaps else None, gap_total_us=sum(gaps),
        idle_us=max(span - busy, 0.0),
        syncs_by_name=_count_by_name(e for e in events if is_sync(e)),
        n_unmapped=sum(1 for r in rows if r.runtime is None),
        regime_hint=hint,
    )


def _count_by_name(evs) -> dict:
    out: dict = {}
    for e in evs:
        out[e.name] = out.get(e.name, 0) + 1
    return out


def per_annotation(rows: list[Row]) -> dict[str, dict]:
    """Zbir vremena i broj operacija na uređaju po record_function oznaci."""
    out: dict[str, dict] = {}
    for r in rows:
        key = r.annotation or "(bez oznake)"
        d = out.setdefault(key, {"n": 0, "device_us": 0.0})
        d["n"] += 1
        d["device_us"] += r.dur_us
    return out


# ---------------------------------------------------------------------------
# Checklista za merenje (statički deo + zastavice izvedene iz trace-a)
# ---------------------------------------------------------------------------

STATIC_CHECKLIST = [
    "GPU vreme meriti CUDA events-ima ili uz synchronize(); nikad sam perf_counter oko launch-a",
    "warmup odvojen; kraj warmup-a po kriterijumu smirenja (±band), ne 'na oko'",
    "tri broja odvojeno: hladan start, prvi poziv po specijalizaciji (dtype/oblik), steady state",
    "≥ 30-100 ponavljanja; izveštaj: median, p10/p90 (ili IQR), n",
    "u merenom delu samo operacija: bez alokacije, .cpu(), print, pravljenja ulaza",
    "reći da li je mereno latencija (poziv + sync) ili protok (niz poziva)",
    "znati da li su podaci u L2 (topli) ili iz DRAM-a; za DRAM protok radni skup >> L2",
    "rezultat brži od fizičke granice = crvena zastavica (keš, nedostaje sync, izbačen posao)",
    "sweep preko oblika (log-razmak + neugodni oblici), ne jedna tačka",
    "profilisati posle warmup-a; profilisano pokretanje NIJE benchmark",
    "zapisati: GPU, driver/CUDA/PyTorch verzije, dtype, oblike, broj niti, stanje keša kompajlera",
]


def checklist(s: Summary, sync_ok: int = 1, gap_warn_us: float = 10.0) -> list[tuple[str, str]]:
    """Vraća listu (status, tekst). status: 'OK', '!' (proveriti) ili '·' (statička stavka)."""
    items = [("·", t) for t in STATIC_CHECKLIST]
    items.append(("OK" if s.gpu_busy_frac >= 0.8 else "!",
                  f"GPU zauzet {s.gpu_busy_frac:.0%} vremena prozora ({s.gpu_busy_us:.0f} / {s.span_us:.0f} us), "
                  f"besposlen {s.idle_us:.0f} us"))
    if s.gap_median_us is not None:
        big = max(s.gap_p90_us or 0.0, s.gap_max_us or 0.0)
        items.append(("OK" if big < gap_warn_us else "!",
                      f"praznine na istom streamu: median {s.gap_median_us:.1f} / p90 {s.gap_p90_us:.1f} / "
                      f"max {s.gap_max_us:.1f} us, ukupno {s.gap_total_us:.0f} us "
                      f"(median sakriva retke velike praznine)"))
    by = ", ".join(f"{k} x{v}" for k, v in sorted(s.syncs_by_name.items())) or "nema"
    items.append(("OK" if s.n_syncs <= sync_ok else "!",
                  f"sinhronizacija u prozoru: {s.n_syncs} ({by}); proveriti koje su iz koda "
                  f"(.item(), .cpu(), print, if tensor), a koje iz samog merenja"))
    if s.n_dtoh:
        items.append(("!", f"kopije device->host: {s.n_dtoh} (svaka obično znači čekanje hosta)"))
    if s.n_htod:
        items.append(("!", f"kopije host->device: {s.n_htod} (da li ulazi treba da budu već na GPU-u?)"))
    if s.n_unmapped:
        items.append(("!", f"{s.n_unmapped} operacija na uređaju bez pronađenog runtime poziva (proveriti trace)"))
    items.append(("·", f"hipoteza: {s.regime_hint}; potvrditi JEDNIM eksperimentom sa jednom promenom"))
    return items


# ---------------------------------------------------------------------------
# Ispis
# ---------------------------------------------------------------------------

def _short(x: Optional[str], n: int) -> str:
    x = "-" if x is None else x
    return x if len(x) <= n else x[: n - 1] + "…"


def format_report(rows: list[Row], s: Summary, max_rows: int = 40) -> str:
    lines = ["MAPIRANJE: oznaka -> operator -> runtime -> operacija na uređaju", ""]
    hdr = f"{'oznaka':14s} {'top op':16s} {'leaf op':22s} {'runtime':20s} {'na uređaju':40s} {'us':>8s}"
    lines += [hdr, "-" * len(hdr)]
    for r in rows[:max_rows]:
        lines.append(f"{_short(r.annotation,14):14s} {_short(r.top_op,16):16s} {_short(r.leaf_op,22):22s} "
                     f"{_short(r.runtime,20):20s} {_short(r.device_op,40):40s} {r.dur_us:8.1f}")
    if len(rows) > max_rows:
        lines.append(f"... još {len(rows) - max_rows} redova")
    lines += ["", "PO OZNACI:"]
    for k, v in per_annotation(rows).items():
        lines.append(f"  {k:20s} operacija na uređaju: {v['n']:4d}   ukupno {v['device_us']:9.1f} us")
    km = "-" if s.kernel_median_us is None else f"{s.kernel_median_us:.1f}"
    gm = "-" if s.gap_median_us is None else f"{s.gap_median_us:.1f}"
    gx = "-" if s.gap_max_us is None else f"{s.gap_max_us:.1f}"
    lines += ["", "METRIKE:",
              f"  prozor {s.span_us:.0f} us | GPU zauzet {s.gpu_busy_frac:.0%} | kernela {s.n_kernels} "
              f"(zbir {s.kernel_sum_us:.0f} us, median {km} us)",
              f"  launch-eva {s.n_launches} | sync {s.n_syncs} | DtoH {s.n_dtoh} | HtoD {s.n_htod} | "
              f"praznine: median {gm} / max {gx} / ukupno {s.gap_total_us:.0f} us | GPU besposlen {s.idle_us:.0f} us",
              f"  hipoteza: {s.regime_hint}",
              "", "CHECKLISTA ZA MERENJE:"]
    lines += [f"  [{st:>2s}] {t}" for st, t in checklist(s)]
    return "\n".join(lines)


def analyze(source) -> tuple[list[Row], Summary, str]:
    ev = load_events(source)
    rows = build_mapping(ev)
    s = summarize(ev, rows)
    return rows, s, format_report(rows, s)


# ---------------------------------------------------------------------------
# Profilisanje postojećeg koda spolja (Colab, T4). Kod koji se meri se NE menja.
# ---------------------------------------------------------------------------

def profile_callable(fn: Callable[[], object], *, warmup: int = 5, steps: int = 5,
                     trace_path: str = "trace.json", record_shapes: bool = True):
    """Pokreće postojeću funkciju bez argumenata pod profilerom i čuva Chrome trace.

    fn se ne menja: oznake (record_function) dodajemo samo oko celog koraka, spolja.
    Ako fn već ima svoje record_function oznake, one će se videti u mapiranju.
    """
    import torch
    from torch.profiler import profile, ProfilerActivity, record_function

    for _ in range(warmup):                        # Oblast 5: warmup van profilisanja
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=record_shapes) as prof:
        for i in range(steps):
            with record_function(f"korak_{i}"):
                fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace_path)
    return analyze(trace_path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("upotreba: python trace_map.py trace.json")
        sys.exit(2)
    print(analyze(sys.argv[1])[2])
