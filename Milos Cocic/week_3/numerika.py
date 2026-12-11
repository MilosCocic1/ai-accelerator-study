"""Nedelja 3, Oblast 5: modeli greške skalarnog proizvoda (čist NumPy, simulacija FP32/FP16 aritmetike)."""
import numpy as np

U32, U16 = 2.0 ** -24, 2.0 ** -11


def dot_sequential(a, b, acc_dtype=np.float32):
    """acc = fma(a_k, b_k, acc) za k = 0..K-1, kao FMA put Triton kernela na T4 (lanac dužine K).
    a, b: (n, K). FMA: proizvod dva float32 je tačan u float64, pa zbir zaokružujemo jednom."""
    acc = np.zeros(a.shape[0], acc_dtype)
    for k in range(a.shape[1]):
        acc = (acc.astype(np.float64) + a[:, k].astype(np.float64) * b[:, k]).astype(acc_dtype)
    return acc


def dot_blocked(a, b, BK=32, acc_dtype=np.float32):
    """Delimičan zbir po bloku od BK, pa dodavanje u akumulator (kao MMA/tile pa acc +=)."""
    acc = np.zeros(a.shape[0], acc_dtype)
    for k0 in range(0, a.shape[1], BK):
        part = dot_sequential(a[:, k0:k0 + BK], b[:, k0:k0 + BK], acc_dtype)
        acc = (acc + part).astype(acc_dtype)
    return acc


def dot_splitk(a, b, S=4, acc_dtype=np.float32):
    K = a.shape[1]; step = -(-K // S)
    parts = [dot_sequential(a[:, i:i + step], b[:, i:i + step], acc_dtype) for i in range(0, K, step)]
    acc = np.zeros(a.shape[0], acc_dtype)
    for p in parts:
        acc = (acc + p).astype(acc_dtype)
    return acc


def rel_err(c, a, b):
    """greška / (|a|·|b|) po skalarnom proizvodu, referenca u float64 (ulazi su tačni u float64)."""
    ref = (a.astype(np.float64) * b).sum(1)
    scale = (np.abs(a.astype(np.float64)) * np.abs(b)).sum(1)
    return np.abs(c.astype(np.float64) - ref) / scale


def matmul_bound(absA_absB, c_ref_abs, K, out_u, acc_u=U32):
    """Error budget za element C (deterministička, "zdrava" granica: važi za SVAKI redosled sabiranja).
        |C - C_ref| <= γ_K·(|A|@|B|)                  akumulacija u FP32 (lanac ne duži od K)
                     + out_u·(|C_ref| + γ_K·(|A|@|B|))  jedno zaokruživanje izlaza u out_dtype
    γ_K = K·u/(1 - K·u). Ulazi se tretiraju kao tačni (referenca = FP64 nad ISTIM ulazima)."""
    g = K * acc_u / (1 - K * acc_u)
    acc = g * absA_absB
    return acc + out_u * (c_ref_abs + acc)


def median_error_u(c, ref, absA_absB, acc_u=U32):
    """Median greške u jedinicama u, normalizovan sa |A|@|B|. Za podatke srednje vrednosti 0
    (koje u testu MI generišemo) ispravan FP32 kod daje ~0,1–0,25 u nezavisno od K (CPU model i T4)."""
    import numpy as _np
    r = _np.abs(_np.asarray(c, _np.float64) - ref) / absA_absB
    return float(_np.median(r)) / acc_u
