# Mapa: operator → kernel / uređaj

SmolLM2-135M, T4, FP32, batch 1, S = 256. Izvor: `o4_mapa.py` i `o5_compile.py`; ceo ispis je u `t4_rezultati/`. Vremena su pod profilerom i služe za **udeo**, ne kao benchmark.

## Eager: 1 045 operatora → 1 225 kernela

| deo modela | operator | kernel | poziva | ukupno |
|---|---|---|---|---|
| projekcije (7 po sloju) i završna | `aten::linear` → `mm` | `volta_sgemm_128x64_tn` | 211 | 15 088 µs |
| isto, spajanje split-K delova | `aten::linear` | `cublasLt::splitKreduce_kernel` | 120 | 981 µs |
| attention | `scaled_dot_product_attention` | `fmha_cutlassF_f32_aligned_64x64_rf_sm75` | 30 | 1 905 µs |
| isto, pomoćni | isto | `vectorized_elementwise_kernel` | 60 | 76 µs |
| RMSNorm, RoPE, SwiGLU | `mul` | elementwise (dve vrste) | 275 | 1 234 µs |
| RMSNorm, RoPE, rezidual | `add` | elementwise (dve vrste) | 182 | 597 µs |
| RMSNorm | `mean` / `pow` / `rsqrt` | reduce / elementwise | 61 / 61 / 61 | 598 µs |
| RoPE | `cat` / `neg` | kopija / elementwise | 61 / 60 | 489 µs |
| SwiGLU | `silu` | elementwise | 30 | 150 µs |
| embedding, maska, pozicije | razni | razni | 13 | ~30 µs |

```
1045 operatora − 2 (.all i .item: samo kopija) + 2 (cumsum: 3 kernela) + 120 (split-K) + 60 (attention) = 1225
```

## Compile: 613 kernela

| kernel | poziva | šta je spojeno |
|---|---|---|
| `volta_sgemm`, `splitKreduce`, `fmha_cutlass` | 211 + 120 + 30 | ništa: pozivi biblioteke ostaju isti |
| `triton_per_fused_…_add_mean_mul_pow_rsqrt` | ≥ 57 | ceo RMSNorm, sa rezidualnim sabiranjem |
| `triton_poi_fused_…_mul_silu` | 30 | SiLU × up |
| `triton_poi_fused__scaled_dot_product…` | 98 | priprema ulaza za attention (u imenu je attention; tačan sadržaj nisam otvarao) |
| `vectorized_elementwise_kernel` | 60 | pomoćni kerneli attention-a (isti broj kao u eager režimu) |

Ispis prikazuje 14 najčešćih vrsta, zbir 609; preostala 4 nisu prikazana.

## Fallback-ovi, graph break-ovi, recompile-ovi

| | nalaz |
|---|---|
| fallback na CPU | **nema**; jedina kopija sa GPU-a je provera maske |
| skrivena sinhronizacija | eager: `transformers/masking_utils.py:760`, jednom po prolazu; compile: nema je |
| graph break-ovi | **0**; `fullgraph=True` prolazi |
| recompile, podrazumevano | 3: početna, prva promena S, prelaz sa batch 1 na batch > 1 |
| recompile, `dynamic=True` | 2: početna i prelaz sa batch 1 na batch > 1 |
| attention | Memory-Efficient; Flash traži sm_80 ili noviji (`sdp_utils.cpp`) |
| BF16 | samo emulacija; nije korišćen |

## Put jedne projekcije (PyTorch v2.14.1, otvorene linije)

```
q_proj(x)                      transformers/models/llama/modeling_llama.py:244
 └─ at::matmul                 aten/src/ATen/native/Linear.cpp:132
     └─ mm                     aten/src/ATen/native/native_functions.yaml:4138
         └─ mm_out_cuda        aten/src/ATen/native/cuda/Blas.cpp:785
             └─ addmm_out_cuda_impl                      Blas.cpp:439
```
Koja se grana dalje izvrši (`blas::gemm` ili cuBLASLt) **nije utvrđeno**.

## Nerešene rupe

1. Koje 4 projekcije po sloju koriste split-K, i zašto.
2. Kojom granom u `Blas.cpp` ide matmul na T4.
3. Zašto je `F.layer_norm` za N = 256 spor (3,41 ekv. prolaza), a `F.rms_norm` nije.
4. Koliko duži zbir kernela u compile režimu (29,6 naspram 21,2 ms) objašnjava niži takt.
5. Drugo čitanje uzanog reda: račun ukazuje na L1, ali brojača nema.
