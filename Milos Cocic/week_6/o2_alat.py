"""Zajednicko za Oblasti 2+: ucitavanje modela, omotac oko istog kesa, snimanje CUDA Graph-a."""
import copy, subprocess, time
import torch
import bench
from referenca import REPO, REV, ucitaj


def ucitaj_model(d, proba, dev):
    dt = dict(fp32=torch.float32, fp16=torch.float16)[d]
    if proba:
        m = ucitaj(True)[0]; f = m.model.rotary_emb.inv_freq.clone(); m = m.to(dt); m.model.rotary_emb.inv_freq = f
        return m
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=dt).eval().to(dev)


def kopija(cache):
    """Nov omotac oko istih tenzora: DynamicLayer.update pravi nov tenzor, pa original ostaje netaknut."""
    c = copy.copy(cache); c.layers = [copy.copy(x) for x in cache.layers]
    return c


def snimi(fn, k=1, proba=False):
    if proba:
        return fn, fn()
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(k): z = fn()
    return g.replay, z


def smi(*a):
    try:
        return subprocess.run(["nvidia-smi", *a], capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        return None


def takt(fn, s=1.5):
    """Posebna runda bez merenja vremena: samo takt i snaga dok se fn ponavlja (prva trecina se baca)."""
    with bench.NvsmiSampler(period_s=0.1) as smp:
        t = time.perf_counter()
        while time.perf_counter() - t < s:
            fn(); torch.cuda.synchronize()
    return bench.state_summary([x for x in smp.samples if x["t"] - t > s / 3])
