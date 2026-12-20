"""Testovi za bench.py koji rade bez GPU-a (čist Python deo)."""
import itertools
import pytest
from bench import summarize, settle_index, abba_order, abba, peak_fp32_tflops, matmul_flops, nvsmi


def test_summarize_basic():
    s = summarize([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert s["median"] == 5.5 and s["n"] == 10 and s["min"] == 1 and s["max"] == 10
    assert s["p10"] == pytest.approx(1.9) and s["p90"] == pytest.approx(9.1)


def test_summarize_empty_raises():
    with pytest.raises(ValueError):
        summarize([])


def test_settle_index_exponential_warmup():
    # odziv prvog reda ka 1.0: 1 + 4*exp(-i/3), pa ravno
    import math
    t = [1 + 4 * math.exp(-i / 3) for i in range(60)]
    i = settle_index(t, window=5, band=0.05)
    assert i is not None and 5 <= i <= 15
    assert all(abs(x - 1) < 0.2 for x in t[i + 5:])


def test_settle_index_ignores_single_spike_after_settling():
    t = [5, 4, 3] + [1.0] * 30
    t[20] = 50.0                      # jedan šiljak: klizni MEDIAN ga ne vidi
    assert settle_index(t, window=5) == 1  # prvi prozor čiji median je u pojasu i tu ostaje


def test_settle_index_never_settles():
    assert settle_index([float(i) for i in range(40)], window=5) is None


def test_settle_index_too_short():
    assert settle_index([1, 2, 3], window=5) is None


def test_abba_order_balanced():
    o = abba_order(3)
    assert o == list("ABBA" * 3)
    firsts = o[0::2]                  # u svakom paru: ko je prvi?
    assert firsts.count("A") == firsts.count("B")


def test_abba_cancels_linear_drift():
    # sistem se zagreva: svako merenje 1% sporije od prethodnog; B je stvarno 10% sporiji od A
    tick = itertools.count()
    a = lambda: 1.00 * (1 + 0.01 * next(tick))
    b = lambda: 1.10 * (1 + 0.01 * next(tick))
    r = abba(a, b, rounds=10)
    assert r["ratio_B_over_A"]["median"] == pytest.approx(1.10, rel=2e-3)


def test_naive_AAAA_BBBB_is_biased_by_drift():
    # kontrolni test: bez naizmeničnosti isti drift lažira razliku
    tick = itertools.count()
    a = [1.00 * (1 + 0.01 * next(tick)) for _ in range(20)]
    b = [1.10 * (1 + 0.01 * next(tick)) for _ in range(20)]
    naive = (sum(b) / 20) / (sum(a) / 20)
    assert naive > 1.25


def test_peak_and_flops():
    assert matmul_flops(2, 3, 4) == 48
    assert peak_fp32_tflops(1590) == pytest.approx(8.14, rel=1e-3)   # T4 nominalno
    assert peak_fp32_tflops(690) == pytest.approx(3.53, rel=1e-2)


def test_nvsmi_returns_none_or_dict():
    s = nvsmi()
    assert s is None or "sm_mhz" in s


def test_sampler_collects_and_summarizes():
    import time
    from bench import NvsmiSampler
    clocks = iter([900, 700, 800] * 100)
    fake = lambda: dict(sm_mhz=float(next(clocks)), power_w=69.0, throttle="0x4")
    with NvsmiSampler(period_s=0.01, query=fake) as smp:
        time.sleep(0.1)
    s = smp.summary()
    assert s["n"] >= 3 and s["sm_mhz"][0] == 700 and s["sm_mhz"][2] == 900
    assert list(s["throttle"]) == ["0x4"]


def test_sampler_without_nvidia_smi():
    from bench import NvsmiSampler
    with NvsmiSampler(period_s=0.01, query=lambda: None):
        pass
    # bez uzoraka -> None, ne izmišljeni brojevi
    s = NvsmiSampler(query=lambda: None); s.samples = []
    assert s.summary() is None


def test_abba_records_slots_in_order():
    t = itertools.count()
    r = abba(lambda: 1.0, lambda: 2.0, rounds=2, clock=lambda: float(next(t)))
    assert [v for v, _, _ in r["slots"]] == list("ABBAABBA")
    assert all(t1 > t0 for _, t0, t1 in r["slots"])


def test_split_by_variant_assigns_samples_to_slots():
    from bench import split_by_variant, state_summary
    slots = [("A", 0.0, 1.0), ("B", 1.0, 3.0), ("B", 3.0, 4.0), ("A", 4.0, 5.0)]
    samples = [dict(t=x, sm_mhz=m, power_w=60.0, throttle="0x4")
               for x, m in [(0.5, 900), (1.5, 1300), (2.5, 1300), (3.5, 1250), (4.5, 950), (9.0, 100)]]
    by = split_by_variant(samples, slots)
    assert [s["sm_mhz"] for s in by["A"]] == [900, 950]           # uzorak van svih slotova (t=9) se odbacuje
    assert state_summary(by["B"])["sm_mhz"][1] == 1300


def test_phases_separates_first_warmup_steady():
    from bench import phases
    import math
    t = [1 + 3 * math.exp(-i / 2) for i in range(40)]
    ph = phases(t, first_ms=2000.0)
    assert ph["first_ms"] == 2000.0 and ph["settle_index"] is not None
    assert ph["steady"]["median"] == pytest.approx(1.0, rel=0.05)
    assert ph["warmup_ms"] > 0


def test_bandwidth():
    from bench import bandwidth, report_bw
    b = bandwidth([1.0, 1.0, 1.0], 238_000_000, 238.0)          # 238 MB za 1 ms = 238 GB/s
    assert abs(b["gbs"] - 238) < 1e-9 and abs(b["frac"] - 1) < 1e-12 and abs(b["ideal_ms"] - 1) < 1e-12
    assert "GB/s" in report_bw("x", [2.0], 238_000_000) and abs(bandwidth([2.0], 238_000_000)["frac"] - 0.5) < 1e-12
