import pytest
from roofline import krov, matmuli_iz_tracea, osetljivost

F = [600, 800, 1000, 1200]


def test_cist_compute_i_cista_memorija():
    assert osetljivost(F, [1e4 / f for f in F])[0] == pytest.approx(-1)
    assert osetljivost(F, [7.0] * 4)[0] == pytest.approx(0)


def test_mesavina_je_izmedju():
    assert -0.7 < osetljivost(F, [1e4 / f + 11 for f in F])[0] < -0.3


def test_mali_raspon_se_odbija():
    with pytest.raises(ValueError):
        osetljivost([1000, 1010, 1020], [1, 1, 1])


def test_krov_kvadratni_fp32_je_n_kroz_6():                     # Nedelja 2: AI = n/6
    ai, c, m = krov(600, 600, 600, 4, 1000)
    assert ai == pytest.approx(100) and c == pytest.approx(5.12) and m == pytest.approx(23.8)


def ev(name, cat, ts, dur, tid=1, **a):
    return dict(ph="X", name=name, cat=cat, ts=ts, dur=dur, tid=tid, args=a)


def test_trace_spaja_split_k_i_preskace_tudje():
    t = [ev("aten::mm", "cpu_op", 0, 10, **{"Input Dims": [[4, 2], [2, 3]]}),
         ev("cudaLaunchKernel", "cuda_runtime", 1, 1, correlation=1), ev("cudaLaunchKernel", "cuda_runtime", 5, 1, correlation=2),
         ev("cudaLaunchKernel", "cuda_runtime", 20, 1, correlation=3),                       # posle mm: tudji kernel
         ev("gemm", "kernel", 30, 70, 7, correlation=1), ev("splitK", "kernel", 100, 8, 7, correlation=2), ev("mul", "kernel", 108, 5, 7, correlation=3)]
    assert matmuli_iz_tracea(t) == {(4, 2, 3): [78.0]}
    assert matmuli_iz_tracea(t, broj=True) == {(4, 2, 3): [2]}
