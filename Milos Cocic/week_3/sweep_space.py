"""Oblast 6, korak 1 (bez GPU-a): prostor tile konfiguracija filtriran MODELOM pre merenja.
Za svaku konfiguraciju: ptxas za sm_75 (registri, spill, shared) -> occupancy -> AI tile-a.
Na T4 merimo samo one koje model ne odbacuje (kao DOE: ne trošiti merenja na unapred izgubljene tačke)."""
import itertools, json, sys
from o3_ptx import ptxas_info
from quant import ctas_per_sm


def enumerate_space(dtype="fp32"):
    rows = []
    for BM, BN, BK, W in itertools.product((32, 64, 128), (32, 64, 128), (16, 32), (2, 4, 8)):
        if BM * BN // (32 * W) < 4:              # < 4 izlaza po niti: premalo posla po niti
            continue
        info = ptxas_info(75, dtype, BM, BN, BK, W, 1)
        occ, lim = ctas_per_sm(info["regs"], W, info["shared"])
        s = 4 if dtype == "fp32" else 2
        r = dict(BM=BM, BN=BN, BK=BK, warps=W, **info, cta_sm=occ, ai=2 * BM * BN / ((BM + BN) * s))
        why = []
        if info["spill_st"] or info["spill_ld"]:
            why.append("spill")
        if occ == 0:
            why.append("ne staje na SM")
        if r["ai"] < 8:
            why.append("AI < 8 (duboko memory-bound)")
        r["odbacena"] = ", ".join(why)
        rows.append(r)
    return rows


if __name__ == "__main__":
    dt = sys.argv[1] if len(sys.argv) > 1 else "fp32"
    rows = enumerate_space(dt)
    print(f"{'BMxBNxBK':>11} {'w':>2} {'reg':>4} {'spill':>6} {'smem':>6} {'CTA/SM':>6} {'AI':>5}  odluka")
    for r in rows:
        print(f"{r['BM']:>4}x{r['BN']:<3}x{r['BK']:<3}{r['warps']:>2} {r['regs']:>4} {r['spill_st']:>6} "
              f"{r['shared']//1024:>5}K {r['cta_sm']:>6} {r['ai']:>5.1f}  {r['odbacena'] or 'MERI SE'}")
    keep = [r for r in rows if not r["odbacena"]]
    print(f"\n{len(rows)} konfiguracija, merimo {len(keep)}")
    json.dump(keep, open(f"sweep_space_{dt}.json", "w"), indent=1)
