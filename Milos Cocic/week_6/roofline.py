"""Cist Python: osetljivost vremena na takt i roofline po obliku matmul-a. Testovi: test_roofline.py"""
import bisect, math, re, statistics


def osetljivost(takt, ms):
    """Nagib prave log(t) po log(f): -1 = vreme prati takt jezgra (compute), 0 = ne zavisi od njega (DRAM). Vraca (nagib, raspon f)."""
    x, y = [math.log(f) for f in takt], [math.log(t) for t in ms]
    mx, my = statistics.fmean(x), statistics.fmean(y)
    d = sum((a - mx) ** 2 for a in x)
    if len(x) < 3 or max(takt) / min(takt) < 1.15:
        raise ValueError("premali raspon takta: nagib nije odredjen")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / d, max(takt) / min(takt)


def krov(M, N, K, bajt, mhz, flop_po_taktu=5120, dram=238e9):
    """(AI, compute plafon, memorijski plafon) u TFLOP/s. A, B se citaju i C pise po jednom; tiling i L2 to menjaju."""
    ai = 2 * M * N * K / ((M * K + K * N + M * N) * bajt)
    return ai, flop_po_taktu * mhz * 1e6 / 1e12, ai * dram / 1e12


def matmuli_iz_tracea(dogadjaji, broj=False):
    """Chrome trace -> {(M, K, N): [us svih kernela jednog aten::mm, ...]}; broj=True vraca broj kernela umesto us. Veza: mm -> runtime poziv (vreme, nit) -> kernel (correlation)."""
    ev = [e for e in dogadjaji if e.get("ph") == "X"]
    mm = sorted((e for e in ev if e["name"] == "aten::mm" and e.get("args", {}).get("Input Dims")), key=lambda e: e["ts"])
    poc = [e["ts"] for e in mm]
    rt = {e["args"]["correlation"]: e for e in ev if re.match("cuda_(runtime|driver)", e.get("cat", "")) and "correlation" in e.get("args", {})}
    zbir = [0.0] * len(mm)
    for k in (e for e in ev if e.get("cat") == "kernel"):
        r = rt.get(k["args"].get("correlation"))
        i = bisect.bisect_right(poc, r["ts"]) - 1 if r else -1
        if i >= 0 and r["tid"] == mm[i]["tid"] and r["ts"] <= mm[i]["ts"] + mm[i]["dur"]:
            zbir[i] += 1 if broj else k["dur"]
    out = {}
    for e, z in zip(mm, zbir):
        (M, K), (_, N) = e["args"]["Input Dims"][:2]
        if z:
            out.setdefault((M, K, N), []).append(z)
    return out
