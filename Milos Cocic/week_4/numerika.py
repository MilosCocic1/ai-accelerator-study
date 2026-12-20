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


# ---------------------------------------------------------------------------
# Nedelja 4, Oblast 2: stabilan softmax
# ---------------------------------------------------------------------------

L2E = np.float32(1.4426950408889634)         # log2(e) zaokružen na FP32 (0x3FB8AA3B, isto kao u PTX-u za tl.exp)


def exp_triton(z):
    """Model tl.exp na T4: mul.f32 pa ex2.approx. Ovde je 2^t idealno zaokružen, pa model pokazuje SAMO grešku množenja
    (pravi ex2.approx dodaje još oko 2 ulp)."""
    t = (np.asarray(z, np.float32) * L2E).astype(np.float32)
    with np.errstate(under="ignore"):
        return np.exp2(t.astype(np.float64)).astype(np.float32)


def softmax_fp(x, dtype=np.float32, exp=np.exp):
    """z = x - max; e = exp(z); e / Σe, SVE u `dtype`, sekvencijalna suma (lanac n)."""
    x = np.asarray(x, dtype)
    with np.errstate(under="ignore"):
        e = exp(x - x.max(-1, keepdims=True)).astype(dtype)
        s = np.cumsum(e, axis=-1, dtype=dtype)[..., -1:]
        return (e / s).astype(dtype)


def softmax_ref64(x):
    x = np.asarray(x, np.float64); e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def softmax_bound(x, acc_u=U32, out_u=None, exp_ulp=3.0, exp_slope=1.25, tiny=2.0 ** -126, merges=0):
    """Zdrava granica |g - g_ref| po ELEMENTU, prvog reda, uz sigurnosni faktor 1/(1-ε).
        relativno:  |z_j|·u   (zaokruživanje x_j - max, pojačano kroz exp)
                  + Σ g_i|z_i|·u  (isto, preko imenioca)
                  + 2·exp_ulp·2u  (greška exp u brojiocu i imeniocu; 1 ulp <= 2u relativno)
                  + (n-1)·u + u   (suma, deljenje)
                  + exp_slope·(|z_j| + Σ g_i|z_i|)·u   (tl.exp = 2^(z·log2e): zaokruživanje proizvoda <= 1 u i
                                          konstante ~0,22 u, oba pojačana sa |z|; exp_slope=0 za exp bez ovog člana)
                  + 8·merges·u   (online softmax: po spajanju tile-a jedan exp (6u), množenje i sabiranje)
        apsolutno:  (n+1)·tiny    (exp ispod najmanjeg normalnog broja: gubitak najviše tiny po sabirku; Σe >= 1)
                  + zaokruživanje izlaza u out_u."""
    x = np.asarray(x, np.float64); n = x.shape[-1]
    z = np.abs(x - x.max(-1, keepdims=True)); g = softmax_ref64(x)
    eps = ((1 + exp_slope) * (z + (g * z).sum(-1, keepdims=True)) + 4 * exp_ulp + n + 8 * merges) * acc_u
    b = g * np.where(eps < 0.5, eps / (1 - np.minimum(eps, 0.5)), np.inf) + (n + 1) * tiny
    b = np.where(np.isfinite(b), b, 1.0)
    return b if out_u is None else b + out_u * (g + b) + 2.0 ** -25


# ---------------------------------------------------------------------------
# Nedelja 4, Oblast 5: varijansa i normalizacija
# ---------------------------------------------------------------------------

def _sum_seq(a, dtype): return np.cumsum(a, axis=-1, dtype=dtype)[..., -1]


def var_naive(x, dtype=np.float32):
    """E[x²] - E[x]², jedan prolaz."""
    x = np.asarray(x, dtype); n = dtype(x.shape[-1])
    return (_sum_seq(x * x, dtype) / n - (_sum_seq(x, dtype) / n) ** 2).astype(dtype)


def var_two_pass(x, dtype=np.float32):
    """Prvo srednja vrednost, pa E[(x - m)²]."""
    x = np.asarray(x, dtype); n = dtype(x.shape[-1]); m = (_sum_seq(x, dtype) / n)[..., None]
    return (_sum_seq((x - m) ** 2, dtype) / n).astype(dtype)


def var_welford(x, dtype=np.float32):
    """Jedan prolaz, rekurzivno: m += d/k; S += d·(x - m_novo)."""
    x = np.asarray(x, dtype); m = np.zeros(x.shape[:-1], dtype); S = np.zeros_like(m)
    for k in range(x.shape[-1]):
        d = x[..., k] - m; m = (m + d / dtype(k + 1)).astype(dtype); S = (S + d * (x[..., k] - m)).astype(dtype)
    return (S / dtype(x.shape[-1])).astype(dtype)


def norm_ref64(x, eps, center):
    x = np.asarray(x, np.float64); c = x - x.mean(-1, keepdims=True) if center else x
    return c / np.sqrt((c * c).mean(-1, keepdims=True) + eps)


def norm_bound(x, eps, center, acc_u=U32, out_u=None, rsqrt_u=8.0):
    """Zdrava granica po elementu za y = c/√(E[c²]+eps), c = x - m (LayerNorm) ili c = x (RMSNorm).
        δm    = γ·E|x| + u·|m|              greška srednje vrednosti raste sa POMERAJEM, ne sa σ
        δc_j  = δm + u·(|c_j| + δm)
        δv    = E[2|c|δc + δc²] + γ·(v + ...)
        |δy|  = δc/s + |y|·(δv/(2 s²) + rsqrt_u·u)    (prvi red, uz faktor 1.1)"""
    x = np.asarray(x, np.float64); n = x.shape[-1]; g = (n + 4) * acc_u / (1 - (n + 4) * acc_u)
    m = x.mean(-1, keepdims=True) if center else 0.0
    c = np.abs(x - m); dm = g * np.abs(x).mean(-1, keepdims=True) if center else 0.0
    dc = dm + acc_u * (c + dm) if center else 0.0 * c
    v = (c * c).mean(-1, keepdims=True); dv = (2 * c * dc + dc * dc).mean(-1, keepdims=True); dv = dv + g * (v + dv) + 2 * acc_u * eps
    s2 = v + eps; y = c / np.sqrt(s2)
    b = 1.1 * (dc / np.sqrt(s2) + y * (dv / (2 * s2) + rsqrt_u * acc_u)) + 2.0 ** -126
    return b if out_u is None else b + out_u * (y + b) + 2.0 ** -25


# ---------------------------------------------------------------------------
# Nedelja 4, Oblast 6: stanja koja se spajaju između tile-ova
# ---------------------------------------------------------------------------

def merge_softmax(a, b):
    """(m, s): m = max, s = Σ exp(x - m). Asocijativno i komutativno, neutralni element (-inf, 0)."""
    (ma, sa), (mb, sb) = a, b
    if sa == 0: return b
    if sb == 0: return a
    m = max(ma, mb)
    return m, sa * np.exp(ma - m) + sb * np.exp(mb - m)


def merge_var(a, b):
    """(n, m, S): broj, srednja vrednost, Σ(x - m)². Chan-Golub-LeVeque; neutralni element (0, 0, 0)."""
    (na, ma, Sa), (nb, mb, Sb) = a, b
    n = na + nb
    if n == 0: return a
    d = mb - ma
    return n, ma + d * nb / n, Sa + Sb + d * d * na * nb / n
