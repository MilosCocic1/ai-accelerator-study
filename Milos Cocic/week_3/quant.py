"""Nedelja 3, Oblast 4: model tile i wave quantization (čist Python)."""
import math

T4 = dict(n_sm=40, regs=65536, smem=65536, warps=32, ctas=16, reg_unit=256)


def ctas_per_sm(regs_per_thread, num_warps, smem_bytes, hw=T4):
    """Occupancy kalkulator (Oblast 2). Registri se dodeljuju po warpu u jedinicama od 256."""
    per_warp = math.ceil(regs_per_thread * 32 / hw["reg_unit"]) * hw["reg_unit"]
    lim = dict(registri=hw["regs"] // (per_warp * num_warps),
               smem=hw["smem"] // smem_bytes if smem_bytes else hw["ctas"],
               warpovi=hw["warps"] // num_warps, max_cta=hw["ctas"])
    return min(lim.values()), lim


def quantization(M, N, K, BM, BN, BK, ctas_sm, n_sm=40):
    """Vraća (tile_eff, k_eff, wave_eff, ukupno, broj CTA-ova, broj talasa)."""
    gm, gn, gk = math.ceil(M / BM), math.ceil(N / BN), math.ceil(K / BK)
    tile_eff = (M * N) / (gm * BM * gn * BN)          # korisni deo izlaznih tile-ova
    k_eff = K / (gk * BK)                              # korisni deo K-petlje (poslednja iteracija)
    ctas, wave = gm * gn, ctas_sm * n_sm
    waves = ctas / wave
    wave_eff = waves / math.ceil(waves)                # poslednji talas delimično prazan
    return tile_eff, k_eff, wave_eff, tile_eff * k_eff * wave_eff, ctas, waves
