# RMSNorm fusion on an NVIDIA T4 and its accuracy on the Tenstorrent ttsim simulator

Miloš Ćoćić, December 2026. Project repository: [github.com/MilosCocic1/rmsnorm-oracle](https://github.com/MilosCocic1/rmsnorm-oracle).
Every number below comes from a committed file; the path is given next to it. Paths without a
repository name are in `rmsnorm-oracle`; `week_N/` paths are in
[ai-accelerator-study](https://github.com/MilosCocic1/ai-accelerator-study), folder `Milos Cocic`.

## Goal and workload

Llama-style models implement RMSNorm as a chain of small operations: upcast to FP32, mean of
squares, add eps, `rsqrt`, multiply, cast back, multiply by the weight. PyTorch also offers a
fused `torch.nn.functional.rms_norm`. The project answers two questions with evidence: is the
fused version safe (numerically equivalent within derived bounds, model quality unchanged), and
is it faster in token generation? The workload is SmolLM2-135M (revision `93efa2f0`, 30 layers,
61 norms), greedy decoding with a 256-token prompt from WikiText-2 and 32 new tokens, batch 1.

A second part checks the TT-NN RMSNorm operator (`ttnn.rms_norm`) for accuracy on the
Tenstorrent Wormhole simulator ttsim, and locates the source of a gain error found there.

## Hardware and software versions

- NVIDIA Tesla T4 (Colab), driver 580.82.07; torch 2.14.1+cu130, transformers 5.27.1
  (`results/t4/latency.json`).
- Model, tokenizer and dataset revisions pinned; weights SHA-256 `80521b40...`
  (`results/t4/model_reference.json`).
- ttnn 0.72.0, ttsim v1.9.1 (Wormhole), sfpi 7.52.0 on a Colab CPU, all downloads checked by
  SHA-256 (`notebooks/ttsim_phase0.ipynb`).
- CPU tests in CI with a pinned environment (`envs/ci.txt`, `.github/workflows/ci.yml`).

## Baseline correctness and performance

Correctness is checked by an oracle, not by comparing two implementations with each other:

- an FP64 reference (`src/rmsnorm_oracle/reference.py`), itself tested on hand-computed cases;
- a derived worst-case per-element error bound for FP32, FP16 and BF16
  (`src/rmsnorm_oracle/error_budget.py`);
- a probabilistic tolerance for a systematic scale error (gain), which shrinks as
  1/sqrt(N_eff), so it catches errors the per-element bound cannot;
- six deliberately wrong implementations (mutants) that the oracle must reject
  (`src/rmsnorm_oracle/mutants.py`, `tests/test_mutants.py`); for example, dividing by N-1 is a
  0.087% scale error that the per-element bound misses in BF16 and the gain check catches;
- model-level checks against a reference made on a CPU: worst layer, logits and perplexity, in
  prefill and decode (`src/rmsnorm_oracle/model_eval.py`, `tests/test_model_quality.py`).

The baseline is the decomposed norm (6 CUDA kernels per call in FP32, 8 in FP16).

## Profiler evidence

Earlier diagnosis on the same model and GPU (`week_6/`): decode is host-bound. In eager mode the
GPU is busy only 9 to 21% of a decode step; the GPU finishes a step in about 6.7 ms while the
host needs 27 to 42 ms to issue it. Removing RMSNorm made the host time 25% shorter in FP32 and
31% in FP16, because the host pays per kernel launch, not per byte.

In this project the kernel counts are measured as a lasting gate (`tests/test_gpu_kernel_count.py`,
`results/t4/kernel_count_tests.txt`), and during the eager measurement the SM clock stays at
690 MHz (FP32) and 585 MHz (FP16) for all variants (`results/t4/latency.json`), consistent with a
GPU that waits for the host.

## Bottleneck hypothesis

Fewer kernel launches per norm shorten the host time per step, and therefore the inter-token
latency (ITL), in eager mode; with `torch.compile` the compiler already fuses the decomposed norm,
so the fused kernel should bring no change. Four hypotheses (H1 kernel counts, H2 eager ITL with
a 15% success threshold in FP32, H3 compiled step within +-5%, H4 quality within fixed
tolerances), the protocol and the rules for an invalid run were committed before the measurement
(`docs/preregistration.md`, commit `213e905`, recorded in `9fb6452`).

## Change made (one variable)

`LlamaRMSNorm.forward` is replaced by `F.rms_norm` through a context manager that patches the
class and restores it (`src/rmsnorm_oracle/hf_patch.py`). Nothing else changes.

## Tests and numerical checks

- CPU: 665 tests in CI, including the oracle, its bounds and the mutants.
- T4: 19/19 GPU tests, including H4 (`results/t4/gpu_tests.xml`). Worst layer FP32 1.57e-06 /
  1.72e-06 (original / fused, tolerance 2e-05), FP16 2.61e-03 / 3.80e-03 (tolerance 3e-02).
- Greedy tokens are identical across variants in 30/30 eager requests per dtype.

## Before/after results with repeats and variance

One session, 30 requests per variant with the first discarded, original, fused and a control
(original again) in rotating order (`benchmarks/decode_latency.py`, `results/t4/latency.txt`):

| | Original p50 | Fused p50 | Change | Decision |
|---|---|---|---|---|
| H1 kernels per call | 6 (FP32) / 8 (FP16) | 1 | | confirmed |
| H2 eager ITL, FP32 | 35.04 ms | 29.41 ms | -16.1% | success (threshold 15%) |
| H2 eager ITL, FP16 | 39.22 ms | 31.50 ms | -19.7% | no threshold |
| H3 compiled step, FP32 / FP16 | | | +0.7% / -0.1% | supported (+-5%) |
| H4 quality | | | all four cases pass | passed |

The control deviates 0.4 to 0.7% (limit 3%), so the run is valid. The per-round ratio
original/fused has p10 0.926 in FP32, and p90 is 34 to 43% above p50: the effect is close to
15%, not a precise 16.1%.

## Accuracy on Tenstorrent ttsim

ttsim executes the same kernels as the hardware but does not model timing, so only accuracy is
measured. With an FP32 destination register, `ttnn.rms_norm` shows a systematic gain error of
about +1.4% in every token (`results/ttsim/phase0.txt`, `phase2.txt`). Each step below had a plan
with a decision rule committed before the run:

1. Math fidelity is not the cause: HiFi3 and HiFi4 differ by 0.010 to 0.015 percentage points
   (`docs/ttsim_phase2_plan.md`). The rule said "confirmed", but it had no size threshold, so the
   formal decision was empty; later rules include one.
2. A composed chain of TT-NN ops reproduces the smaller 16-bit bias and locates it in the
   reduction, but not the FP32 bias (`docs/ttsim_phase2b_plan.md`, `results/ttsim/phase2b.txt`).
3. Reading the v0.72.0 source suggested that a separate FP32 accumulation path truncates the
   running sum (`docs/ttsim_phase3_source_notes.md`). Turning that path off with
   `legacy_reduction=True` left the bias at +1.23 to +1.32%: refuted (`results/ttsim/phase3b.txt`).
4. Kernels of our own, run through `ttnn.generic_op`, isolate the reduction
   (`kernels/ttsim/reduce/`, `docs/ttsim_phase3c_plan.md`): `reduce_tile` accumulated over 18 tiles
   gives +1.33 to +1.41%, the same reduction per tile summed on the host +0.16 to +0.17%, a matmul
   reduction +0.11%. Decision: the bias is in the accumulation across tiles. A model committed
   before the run (running sum truncated to BF16 after each tile, `results/ttsim/h1_model.txt`)
   matches our kernel in 184 of 192 tokens to five decimals.

## Trade-offs, limitations, reproduction

- The fused norm helps only in eager mode; with `torch.compile` it brings nothing measurable.
- H3 FP32: the SM clock differed between variants in the untimed clock rounds (1575 / 1350 /
  1500 MHz), so equal compiled times do not prove equal cost.
- One GPU type, one model, batch 1, one session; absolute times differ between Colab sessions
  (an earlier session with an earlier version of the code gave 14.9%, `week_7/`), so only
  within-session ratios are meaningful.
- ttsim results hold for the simulator; silicon was not tested. About 0.09 to 0.10 percentage
  points between our kernel and the fused one are not located, and the instruction behind the
  truncation is not identified.

Reproduction (full commands in the repository README):

```bash
pip install -r envs/ci.txt && pip install --no-deps -e . && pytest -m cpu      # any CPU
python scripts/make_model_reference.py                                          # CPU reference
pytest -m gpu --junitxml=results/t4/gpu_tests.xml && python benchmarks/decode_latency.py  # T4
# ttsim: notebooks/ttsim_phase0.ipynb ... ttsim_phase3c.ipynb on a Colab CPU
```
