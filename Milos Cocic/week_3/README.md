# Nedelja 3: Matrix math + tiling — artefakt

Tiled matmul u Tritonu sa sweep-om veličine tile-a, poređenjem prema referenci (FP64) i cuBLAS-u, testovima za ivične oblike, analizom numeričke greške i zajedničkim benchmark harness-om. Rađeno na Colab **Tesla T4** (CC 7.5, 40 SM, limit 70 W), Triton 3.8.0, PyTorch 2.14.1.

## Glavni rezultati (T4)

| šta | rezultat |
|---|---|
| ispravnost | svi testovi prolaze na CPU-u (interpreter) i na T4; error budget zdrav i osetljiv, 5/5 mutanata uhvaćeno |
| Triton FP32 naspram cuBLAS FP32 (2048³) | najbolji tile 64×128×32 w4: **1,09×** cuBLAS-a (3,6 TF); 64×64×32: 1,06–1,15× |
| Triton FP32 naspram cuBLAS (1120²×2048) | najbolji 32×128×16: **1,34×**; redosled tile-ova obrnut zbog kvantizacije |
| Triton FP16 na T4 | **24× sporiji** od cuBLAS-a: na sm_75 nema `mma`, plus 255 registara i spill; `upcast=True` → 4× brže |
| numerika | Triton FP32 = sekvencijalni FMA model (±3%); FP16: zaokruživanje izlaza ~1 000× veće od akumulacije |
| cuBLAS split-K | S = 5 (K = 4096) i S = 10 (K = 16 384) iz grid-a; objašnjava ravnu krivu greške (∝ √K/S) |
| merenje | sporiji kernel dobija viši takt pod limitom snage (44/44); compile „7% brži" sekvencijalno, 1,00 sa ABBA |

## Fajlovi

| fajl | uloga |
|---|---|
| `tiled_triton.py` | Triton tiled matmul: grouped ordering, maske, FP32 akumulator, nekontinualni ulazi, `upcast`, `out_dtype` |
| `numerika.py` | modeli greške (sekvencijalno, blokovano, split-K), `matmul_bound` (error budget), `median_error_u` |
| `quant.py` | occupancy kalkulator za T4, model tile/wave quantization |
| `bench.py` | events/CUDA Graph, `settle_index`, `phases`, `cold_start`, ABBA sa slotovima, `NvsmiSampler` (NVML), `split_by_variant` |
| `test_tiled.py` | ivični oblici, view/stride/offset, M/N/K = 0, NaN/inf, guard band, determinizam, error budget, median provera |
| `test_numerika.py` | testovi samog orakla: zdrav za svaki redosled, osetljiv na FP16 akumulator i BF16 ulaze |
| `test_bench.py` | statistika, settle, ABBA (poništava drift), slotovi, faze, sampler |
| `mutate.py` | mutaciono testiranje kernela |
| `o3_ptx.py`, `sweep_space.py` | kompajliranje za sm_75 bez GPU-a: `mma`/`fma`, registri, spill, shared; filtriranje prostora tile-ova |
| `tile_sweep.py` ⚠️ | sweep 44 konfiguracije × 2 oblika, ABBA sa cuBLAS sidrom, takt po varijanti → `tile_sweep_results.json` |
| `o6_phases.py` ⚠️ | hladan start, faze, FP32/FP16/BF16, eager naspram `torch.compile` |
| `o1…o6_*.py` | primeri, provere pitanja i analize po oblastima |
| `t4_rezultati/` | sirovi izlazi sa T4 (9.12.2026) |
| `Treca_nedelja_tiling.ipynb` | notebook-podsetnik (izvršen na CPU-u; T4 rezultati upisani ispod ⚠️ ćelija) |

⚠️ = treba GPU; bez GPU-a se skripta preskače sa porukom.

## Pokretanje u Colabu

1. Iskopiraj ceo folder u `My Drive/accel_study/week_3/`.
2. *Runtime → Change runtime type → T4 GPU*.
3. U ćeliji:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/accel_study/week_3

!python -m pytest -q test_bench.py test_numerika.py test_tiled.py   # ~1 min na GPU-u (JIT za mnogo oblika)
!python o3_ptx.py              # bez GPU-a: da li Triton spušta tl.dot na mma za sm_75
!python tile_sweep.py          # ~5–8 min; ili: !python tile_sweep.py 2048
!python o6_phases.py           # ~2 min
!python o6_analiza.py t4_rezultati/6_o6_sweep_phases.txt
```

Ili otvori `Treca_nedelja_tiling.ipynb` i pokreni redom (*Runtime → Run all*).

**Lokalno bez GPU-a:** `pip install torch triton pytest numpy`, pa isto. Testovi idu kroz Triton interpreter (`TRITON_INTERPRET=1` se postavlja sam).

## Pravila merenja ugrađena u kod

- ispravnost pre brzine (svaka konfiguracija prolazi error budget pre merenja)
- prvi poziv (JIT), warmup do smirenja i steady state se mere odvojeno; hladan start u novom procesu
- poređenje dve varijante samo naizmenično (ABBA); u sweep-u svaka konfiguracija prema istom sidru (cuBLAS)
- takt i snaga uzorkovani tokom merenja i dodeljeni varijanti; % vrha na taktu te varijante
- FMA se poredi sa FMA (Triton FP32 ↔ cuBLAS FP32); cuBLAS FP16 (HMMA) samo kao gornja referenca

## Ograničenja

- Jedan GPU (T4), jedna Colab instanca; ±20% varijacija takta između sesija. Razlike < ~5% u odnosu prema sidru nisu proglašene.
- Takt po slotu je dovoljno precizan za trend, ali ne za apsolutni % vrha (±10%; jedan izračun je dao 119%).
- Objašnjenje sporosti Triton FP16 (spill) je iz statičke analize i eksperimenta, bez hardverskih brojača (Nsight Compute na Colabu nije dostupan).
- Tile sweep: jedno ABBA merenje (2 runde) po konfiguraciji i obliku.
- `mutate.py` je pravljen za CPU interpreter. Na GPU-u bi upis bez maske mogao tiho da prođe.
