"""
Nedelja 1: referentne implementacije (golden model).

Skalarne funkcije sa *_ref su namerno spore i jednostavne. Pisane su eksplicitnim
petljama da bi se videlo šta hardver zaista mora da uradi, i služe kao referenca
sa kojom se porede brže implementacije (NumPy, kasnije GPU kerneli).

Pravilo: *_ref funkcije ne koriste np.sum / np.max / np.exp / @ nad celim nizom.
Inače bi referenca delila iste pretpostavke kao implementacija koju testiramo.
"""
import math

import numpy as np


# ---------------------------------------------------------------- redukcija

def sum_ref(x, axis=-1, acc_dtype=np.float32):
    """Suma po jednoj osi, skalarnom petljom i sa eksplicitnim akumulatorom.

    acc_dtype je namerno parametar: u kernelu je akumulator registar, a njegov
    dtype je odluka (vidi oblast 3, gde FP16 akumulator zaglavi na 2048).
    Rezultat ima shape kao x bez ose `axis`.
    """
    x = np.asarray(x)
    xm = np.moveaxis(x, axis, -1)            # osa redukcije ide na kraj
    out_shape = xm.shape[:-1]
    n = xm.shape[-1]
    rows = xm.reshape(-1, n)                 # svaki red = jedna redukcija
    out = np.empty(rows.shape[0], dtype=acc_dtype)
    for r in range(rows.shape[0]):
        acc = acc_dtype(0)
        for k in range(n):
            acc = acc_dtype(acc + acc_dtype(rows[r, k]))
        out[r] = acc
    return out.reshape(out_shape)


# ---------------------------------------------------------------- matmul

def matmul_ref(A, B, acc_dtype=np.float32):
    """C = A @ B za 2-D matrice: (M, K) @ (K, N) -> (M, N).

    Petlje i -> j -> k. Unutrašnja petlja čita A[i, k] redom (korak 4 B),
    a B[k, j] niz kolonu (korak N * 4 B). Broj operacija: 2 * M * N * K FLOP.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"matmul_ref očekuje 2-D ulaze, dobio {A.shape} i {B.shape}")
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"unutrašnje dimenzije se ne slažu: {A.shape} @ {B.shape}")
    C = np.zeros((M, N), dtype=acc_dtype)
    for i in range(M):
        for j in range(N):
            acc = acc_dtype(0)                       # eksplicitni akumulator
            for k in range(K):
                acc = acc_dtype(acc + acc_dtype(A[i, k]) * acc_dtype(B[k, j]))
            C[i, j] = acc
    return C


def matmul_bt_ref(A, B, acc_dtype=np.float32):
    """Isto kao matmul_ref, ali sa B unapred transponovanim u contiguous raspored.

    Bt = B.T.copy() ima shape (N, K), pa se u unutrašnjoj petlji i A i Bt čitaju
    redom (korak 4 B). Rezultat mora biti identičan matmul_ref.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"unutrašnje dimenzije se ne slažu: {A.shape} @ {B.shape}")
    Bt = np.ascontiguousarray(B.T)           # isto što i B.T.copy()
    C = np.zeros((M, N), dtype=acc_dtype)
    for i in range(M):
        for j in range(N):
            acc = acc_dtype(0)
            for k in range(K):
                acc = acc_dtype(acc + acc_dtype(A[i, k]) * acc_dtype(Bt[j, k]))
            C[i, j] = acc
    return C


def matmul_flops(M, N, K):
    """Broj FLOP-ova za (M, K) @ (K, N): množenje + sabiranje po elementu."""
    return 2 * M * N * K


# ---------------------------------------------------------------- softmax

def softmax_ref(x, axis=-1):
    """Stabilan softmax po osi `axis`, skalarnim petljama (u float64).

    Za svaki red: (1) nađi max, (2) sumiraj exp(x - max), (3) podeli.
    To su dve redukcije nad istom osom, dakle dva prolaza kroz podatke.
    """
    x = np.asarray(x, dtype=np.float64)
    xm = np.moveaxis(x, axis, -1)
    shape = xm.shape
    n = shape[-1]
    rows = xm.reshape(-1, n)
    out = np.empty_like(rows)
    for r in range(rows.shape[0]):
        m = -math.inf
        for k in range(n):                   # prolaz 1: max
            if rows[r, k] > m:
                m = rows[r, k]
        s = 0.0
        for k in range(n):                   # prolaz 2: suma exp
            s += math.exp(rows[r, k] - m)
        for k in range(n):                   # normalizacija
            out[r, k] = math.exp(rows[r, k] - m) / s
    return np.moveaxis(out.reshape(shape), -1, axis)


def softmax(x, axis=-1):
    """Vektorizovana (brza) verzija, to je implementacija koju testiramo.

    keepdims=True ostavlja redukovanu osu na mestu kao 1, pa broadcasting
    radi za bilo koji shape i bilo koju osu.
    """
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
