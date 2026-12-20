"""Zajednički benchmark harness (otvoreno iz Nedelje 2, jezgro u Nedelji 3 / Oblast 3).

Čist Python (testirano u test_bench.py bez GPU-a):
    summarize, settle_index, abba_order, abba, peak_fp32_tflops, matmul_flops
Zahteva CUDA (Colab T4):
    nvsmi, time_events, time_graph, cuda_timer

Pravila iz Nedelje 2 ugrađena u API:
  - GPU vreme samo CUDA events-ima ili kroz CUDA Graph (mali kerneli), nikad perf_counter oko launch-a
  - warmup se ne broji; kraj warmup-a se TRAŽI (settle_index), ne pogađa
  - izveštaj = median + p10/p90 + n, uz takt/snagu (nvsmi) pre i posle merenja
  - poređenje dve varijante = naizmenično (ABBA), ne "prvo sve A pa sve B"
"""
from __future__ import annotations

import statistics
import subprocess
import time
from typing import Callable, Optional, Sequence

# ---------------------------------------------------------------------------
# Statistika (čist Python)
# ---------------------------------------------------------------------------


def _pct(xs: Sequence[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(times: Sequence[float]) -> dict:
    """median, p10, p90, min, max, n. Jedinica ista kao ulaz (ovde ms)."""
    if not times:
        raise ValueError("prazan niz merenja")
    return dict(median=statistics.median(times), p10=_pct(times, 0.1), p90=_pct(times, 0.9),
                min=min(times), max=max(times), n=len(times))


def settle_index(times: Sequence[float], window: int = 5, band: float = 0.05) -> Optional[int]:
    """Prvi indeks od kog SVI kasniji klizni median-i (prozor `window`) ostaju u ±band oko
    referentnog steady-state nivoa (median druge polovine niza). Kao 'settling time' odziva:
    ne kad prvi put uđe u pojas, nego kad u njemu OSTANE. None ako se nikad ne smiri."""
    n = len(times)
    if n < 2 * window:
        return None
    ref = statistics.median(times[n // 2:])
    meds = [statistics.median(times[i:i + window]) for i in range(n - window + 1)]
    inside = [abs(m - ref) <= band * ref for m in meds]
    if not inside[-1]:
        return None
    i = len(inside) - 1
    while i > 0 and inside[i - 1]:
        i -= 1
    return i


def abba_order(rounds: int) -> list[str]:
    """ABBA ABBA ...: svaka varijanta podjednako često prva i druga, linearni drift se poništi."""
    return ["A", "B", "B", "A"] * rounds


def abba(measure_a: Callable[[], float], measure_b: Callable[[], float], rounds: int = 10,
         clock: Callable[[], float] = time.perf_counter) -> dict:
    """Naizmenično merenje. measure_* vraća jedan broj (npr. median jednog bloka u ms).
    Vraća sažetak po varijanti, odnos B/A po rundi (parovi su bliski u vremenu -> manje drifta)
    i `slots`: [(varijanta, t_pocetak, t_kraj)] da se uzorci takta mogu dodeliti VARIJANTI (split_by_variant)."""
    res = {"A": [], "B": []}
    slots = []
    for v in abba_order(rounds):
        t0 = clock()
        res[v].append((measure_a if v == "A" else measure_b)())
        slots.append((v, t0, clock()))
    ratios = [(b1 + b2) / (a1 + a2) for a1, a2, b1, b2 in
              zip(res["A"][0::2], res["A"][1::2], res["B"][0::2], res["B"][1::2])]
    return dict(A=summarize(res["A"]), B=summarize(res["B"]), ratio_B_over_A=summarize(ratios),
                raw=res, slots=slots)


def split_by_variant(samples: Sequence[dict], slots: Sequence[tuple]) -> dict:
    """Dodeljuje vremenski označene uzorke (polje 't') varijanti čiji slot ih sadrži.
    Rešava problem iz Oblasti 3: stanje cele ABBA serije je mešavina obe varijante."""
    out: dict = {}
    for smp in samples:
        for v, t0, t1 in slots:
            if t0 <= smp["t"] <= t1:
                out.setdefault(v, []).append(smp)
                break
    return out


def state_summary(samples: Sequence[dict]) -> Optional[dict]:
    ok = [x for x in samples if x.get("sm_mhz") is not None]
    if not ok:
        return None
    tri = lambda k: (min(x[k] for x in ok), statistics.median(x[k] for x in ok), max(x[k] for x in ok))
    thr: dict = {}
    for x in ok:
        thr[x["throttle"]] = thr.get(x["throttle"], 0) + 1
    return dict(sm_mhz=tri("sm_mhz"), power_w=tri("power_w"), throttle=thr, n=len(ok))


def phases(times: Sequence[float], first_ms: float, window: int = 5, band: float = 0.05) -> dict:
    """Odvaja faze iz niza merenja po pozivu (Nedelja 2): prvi poziv (JIT/autotune), warmup do smirenja
    (settle_index), steady state. `times` su pozivi POSLE prvog."""
    i = settle_index(times, window, band)
    steady = times[i:] if i is not None else []
    return dict(first_ms=first_ms, settle_index=i, warmup_ms=sum(times[:i]) if i is not None else None,
                steady=summarize(steady) if steady else None)


# ---------------------------------------------------------------------------
# Krovovi (čist Python)
# ---------------------------------------------------------------------------

def matmul_flops(M: int, N: int, K: int) -> int:
    return 2 * M * N * K


def peak_fp32_tflops(sm_clock_mhz: float, cuda_cores: int = 2560) -> float:
    """T4: 2 560 FP32 jezgara × 2 FLOP (FMA) × takt. Računati na IZMERENOM taktu."""
    return cuda_cores * 2 * sm_clock_mhz * 1e6 / 1e12


# ---------------------------------------------------------------------------
# GPU deo (Colab T4)
# ---------------------------------------------------------------------------

_NVSMI_FIELDS = "clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active"


_NVML = None


def _nvml():
    """pynvml (paket nvidia-ml-py) ako je instaliran: upit u procesu, bez subprocess-a."""
    global _NVML
    if _NVML is None:
        try:
            import pynvml
            pynvml.nvmlInit()
            _NVML = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
        except Exception:
            _NVML = False
    return _NVML or None


def nvsmi() -> Optional[dict]:
    """Jedan snimak stanja GPU-a: NVML ako postoji, inače nvidia-smi. None ako ni jedno nije dostupno."""
    nv = _nvml()
    if nv:
        pynvml, h = nv
        return dict(sm_mhz=float(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)),
                    max_sm_mhz=float(pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)),
                    power_w=pynvml.nvmlDeviceGetPowerUsage(h) / 1000,
                    power_limit_w=pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
                    temp_c=float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
                    throttle=hex(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={_NVSMI_FIELDS}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
    except (FileNotFoundError, subprocess.TimeoutExpired, IndexError):
        return None
    v = [x.strip() for x in out.split(",")]
    num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None
    return dict(sm_mhz=num(v[0]), max_sm_mhz=num(v[1]), power_w=num(v[2]), power_limit_w=num(v[3]),
                temp_c=num(v[4]), throttle=v[5])


def time_events(fn: Callable[[], object], n_rep: int = 50, n_warmup: int = 10, inner: int = 1) -> list[float]:
    """ms po pozivu, CUDA events. inner > 1: više poziva između para eventova (protok, manje host šuma).
    Pažnja (Nedelja 2): za male kernele sa inner=1 events mere i čekanje na host -> koristi time_graph."""
    import torch
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(n_rep):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) / inner)
    return out


def time_graph(fn: Callable[[], object], n_rep: int = 20, inner: int = 100, n_warmup: int = 3) -> list[float]:
    """ms po pozivu: `inner` poziva snimljeno u jedan CUDA Graph i pušteno jednim launch-om.
    Meri pravo trajanje kernela bez host overhead-a (fn mora biti bez sync-a i alokacija van pool-a)."""
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(n_warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    return [t / inner for t in time_events(g.replay, n_rep=n_rep, n_warmup=2, inner=1)]


def cuda_timer(fn: Callable[[], object], n_rep: int = 10, n_warmup: int = 0, inner: int = 5) -> Callable[[], float]:
    """Pravi measure_* za abba(): jedan blok merenja -> median ms."""
    return lambda: statistics.median(time_events(fn, n_rep=n_rep, n_warmup=n_warmup, inner=inner))


def cold_start(setup: str, call: str, python: str = "python") -> dict:
    """Hladan start u NOVOM procesu: import + CUDA kontekst + prvi poziv (+ JIT ako keš ne pomaže).
    setup/call su Python izvorni kod; vraća vremena u ms. Primer:
        cold_start("import torch; a=torch.randn(1024,1024,device='cuda')", "a@a")"""
    code = (
        "import time; t0=time.perf_counter()\n" + setup + "\n"
        "import torch; torch.cuda.synchronize(); t1=time.perf_counter()\n" + call + "\n"
        "torch.cuda.synchronize(); t2=time.perf_counter()\n" + call + "\n"
        "torch.cuda.synchronize(); t3=time.perf_counter()\n"
        "print('COLD', (t1-t0)*1e3, (t2-t1)*1e3, (t3-t2)*1e3)")
    out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=600)
    line = [l for l in out.stdout.splitlines() if l.startswith("COLD")]
    if not line:
        raise RuntimeError(out.stderr[-500:])
    setup_ms, first_ms, second_ms = map(float, line[0].split()[1:])
    return dict(setup_ms=setup_ms, first_call_ms=first_ms, second_call_ms=second_ms)


class NvsmiSampler:
    """Uzorkuje nvsmi() u pozadinskoj niti TOKOM merenja (Nedelja 2: takt se menja usred merenja,
    pa snimak pre/posle nije stanje merenja). Upotreba:
        with NvsmiSampler() as smp: ...merenje...
        smp.summary() -> {'sm_mhz': (min, median, max), 'power_w': (...), 'throttle': {...}, 'n': k}"""

    def __init__(self, period_s: float = 0.05, query: Callable[[], Optional[dict]] = None):
        self.period_s, self.query, self.samples = period_s, query or nvsmi, []

    def __enter__(self):
        import threading
        self._stop = threading.Event()
        def run():
            while not self._stop.is_set():
                q = self.query()
                if q:
                    q = dict(q, t=time.perf_counter())
                    self.samples.append(q)
                self._stop.wait(self.period_s)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        return False

    def summary(self) -> Optional[dict]:
        return state_summary(self.samples)


def report(name: str, times_ms: Sequence[float], flops: Optional[int] = None) -> str:
    s = summarize(times_ms)
    line = f"{name:28s} median {s['median']:8.3f} ms  (p10 {s['p10']:.3f} / p90 {s['p90']:.3f}, n={s['n']})"
    if flops:
        line += f"  {flops / (s['median'] * 1e-3) / 1e12:6.2f} TF"
    return line


def bandwidth(times_ms: Sequence[float], bytes_: int, dram_gbs: float = 238.0) -> dict:
    """Za memory-bound kernele: efektivni GB/s i udeo IZMERENOG DRAM protoka (T4, Nedelja 2: 232-244 GB/s).
    `bytes_` = bajtovi koje algoritam MORA da prenese. Udeo > 1 znači: L2 pogoci ili pogrešno brojanje bajtova."""
    gbs = bytes_ / (statistics.median(times_ms) * 1e-3) / 1e9
    return dict(gbs=gbs, frac=gbs / dram_gbs, ideal_ms=bytes_ / (dram_gbs * 1e9) * 1e3)


def report_bw(name: str, times_ms: Sequence[float], bytes_: int, dram_gbs: float = 238.0) -> str:
    b = bandwidth(times_ms, bytes_, dram_gbs)
    return report(name, times_ms) + f"  {b['gbs']:6.1f} GB/s  ({b['frac']:.0%} izmerenog DRAM-a, ideal {b['ideal_ms']:.3f} ms)"


def state_line(smp: Optional[dict]) -> str:
    """Stanje GPU-a TOKOM cele ABBA serije (zajedničko za obe varijante, jer se smenjuju)."""
    if not smp:
        return "stanje: nvidia-smi nedostupan"
    (a, m, b), (pa, pm, pb) = smp["sm_mhz"], smp["power_w"]
    return (f"stanje tokom merenja (n={smp['n']}): takt {a:.0f}/{m:.0f}/{b:.0f} MHz (min/med/max), "
            f"snaga {pa:.1f}/{pm:.1f}/{pb:.1f} W, throttle {smp['throttle']}")
