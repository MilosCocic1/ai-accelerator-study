# Interview story

Project: [rmsnorm-oracle](https://github.com/MilosCocic1/rmsnorm-oracle). Full write-up:
`Technical_report.md`. Every number below has a source file in the repository; the question bank
at the end lists where.

## 60 seconds

I come from automotive control software, where you never trust a model until it matches a
reference. I applied that to AI accelerators. I took one small operator, RMSNorm, in a real
model, SmolLM2-135M, and asked two questions: is the fused PyTorch version safe, and is it
faster? For "safe" I built an oracle: an FP64 reference, a derived error bound, and six broken
implementations it must reject. For "faster" I wrote the hypotheses and thresholds down and
committed them before measuring. On a T4, decode is host-bound, so cutting six kernels to one
made token latency 16% shorter in FP32, just above my 15% threshold, and with torch.compile it
changed nothing, as predicted. Then I ran Tenstorrent's RMSNorm on their simulator, found a
1.4% gain error, and narrowed it down over four experiments, the last with kernels I wrote
myself, to the accumulation across tiles in the reduction.

## 5 minutes

**Why this project.** I have almost four years in automotive control and ADAS software:
Model-in-the-Loop development, where the implementation is always checked against a reference
model. AI accelerator work has the same shape: a reference, an implementation on unusual
hardware, and numerics you cannot take on faith. I wanted one project that shows I can bring up
a model, find the bottleneck, change one thing, and prove both correctness and speed.

**Correctness first.** Comparing two implementations with each other proves nothing if they
share a mistake, so everything is compared with an FP64 reference that is itself tested on cases
I computed by hand. For each format I derived a worst-case per-element bound. That bound cannot
see a small systematic scale error: dividing by N-1 instead of N is a 0.087% error, below one
BF16 rounding. So I added a gain fit over many elements, whose tolerance shrinks with the square
root of the number of elements. Six mutants check that the oracle actually fails when it should.
At model level I compare layers, logits and perplexity with a reference made on a CPU, with
every revision pinned.

**The bottleneck and the change.** Profiling showed that decode on a T4 for a 135M model is
host-bound: the GPU is busy only 9 to 21% of a step, and the host pays per kernel launch.
The decomposed norm is 6 kernels in FP32 and 8 in FP16; the fused one is 1. Before measuring I
committed four hypotheses: the kernel counts, at least 15% shorter ITL in FP32 to call it a
success, no change beyond 5% with torch.compile, and quality within fixed tolerances, plus rules
that make a run invalid, such as a control variant drifting more than 3%.

**Results.** One session, 30 requests per variant, variants rotating with a control. FP32 ITL
went from 35.04 to 29.41 ms, 16.1% shorter, so H2 is a success by the rule. I am careful with
that number: an earlier session gave 14.9%, and the per-round ratio has p10 0.926, so the honest
statement is "close to 15%". FP16 is 19.7% shorter. With torch.compile the change is within
1%, because the compiler already fuses the norm. Quality passes everywhere, and greedy tokens are
identical.

**Tenstorrent.** I then ran `ttnn.rms_norm` on the Wormhole simulator, which gives accuracy but
no timing. With an FP32 accumulator it had a +1.4% gain error in every token. Each experiment had
a plan with a decision rule committed first. Math fidelity was excluded. One plan's rule said
"confirmed" on a 0.015-point difference, which taught me that a decision rule needs a size
threshold, not only a direction. A composed chain of operations located the smaller 16-bit bias
in the reduction. Reading the kernel source gave a hypothesis about a special FP32 accumulation
path; a library switch that turns that path off refuted it. Finally I wrote my own reader,
compute and writer kernels and ran the reduction four ways: accumulated over 18 tiles it
reproduces the bias, per tile it does not. A simple model, running sum truncated to BF16 after
each tile, committed before that run, matches my kernel in 184 of 192 tokens.

**How I worked.** I used GitHub Copilot to write files and Claude to review them; I ran every
test and made every commit myself. Several times the review caught a claim stronger than the
data, and the README states the limits: one GPU, one model, batch 1, simulator only for
Tenstorrent.

## Question bank

Answers are added after interview preparation, as a separate commit. Questions are grouped in
the order of the story; each has the file that holds the evidence.

### Oracle and numerics
1. Why must the FP64 reference not call `F.rms_norm`, and how did you verify the reference?
   `tests/test_reference.py`
2. What is the largest relative error of one BF16 rounding, and why?
   `src/rmsnorm_oracle/error_budget.py`
3. How did you derive the per-element bound, why is it independent of summation order, and why
   does it depend on the weight for subnormal FP16 outputs? `src/rmsnorm_oracle/error_budget.py`
4. Why does a test on ordinary inputs not notice a missing eps, and which input does?
   `tests/test_error_budget.py`
5. Why is `divide_by_n_minus_1` caught in FP32 and FP16 but never by the per-element bound in
   BF16? `tests/test_mutants.py`
6. Why does the gain tolerance shrink as 1/sqrt(N_eff) while the per-element bound does not, and
   which assumption makes it probabilistic? `tests/test_metrics.py`
7. Why does the non-contiguous test use a tolerance of 576 x 2^-53 instead of bitwise equality?
   `tests/test_reference.py`

### Engineering
8. Why does `pyproject.toml` give torch as a range while CI pins exact versions? `pyproject.toml`
9. What would pip do to torch without `--no-deps` in CI? `.github/workflows/ci.yml`
10. Why does the patch replace `forward` on the class and restore it in `finally`, and what
    does a bit-identical result for `original` prove? `tests/test_hf_patch.py`
11. Why do the reference script and the GPU test share one module, and why does the test fail
    instead of skip on a hash mismatch? `src/rmsnorm_oracle/model_eval.py`
12. You refactored the code after the first measurements. How did you keep the evidence honest?
    `docs/preregistration.md`, `results/t4/`

### T4 measurement
13. How do you show that decode is host-bound, and that the gain comes from the host?
    `results/t4/latency.json` (clock), `week_6/`
14. Why is a kernel count a better lasting gate than a timing on Colab?
    `tests/test_gpu_kernel_count.py`
15. Why were the threshold, the control and the invalid-run rules committed before measuring,
    and what is wrong with re-running until 15% is crossed? `docs/preregistration.md`
16. H2 is a success at 16.1%. Why does the README say "close to 15%"? `results/t4/latency.txt`
17. Ratio of medians versus median of per-round ratios: what is the difference?
    `results/t4/latency.json`
18. Why does every compiled variant get its own model copy, and why record `rms_norm` nodes per
    graph? `benchmarks/decode_latency.py`
19. Why does the fused norm bring nothing with torch.compile, and why is H3 "supported" without
    claiming equal cost? `results/t4/latency.txt`
20. If compile with a static cache gives a bigger gain, why fuse RMSNorm at all?

### Tenstorrent ttsim
21. Why may nothing about speed be claimed from ttsim? `notebooks/ttsim_phase0.ipynb`
22. Describe the ttsim bring-up failures as symptom, cause, fix. `notebooks/ttsim_phase0.ipynb`
23. Why did an FP32 accumulator lower the noise but raise the total error? What are gain and
    noise error? `results/ttsim/phase0.txt`
24. Why was the phase 2 decision formally "confirmed" but empty, and what must a decision rule
    have? `docs/ttsim_phase2_plan.md`
25. In the composed chain, why does an error in the sum of squares contribute -1/2 of itself to
    the gain, and an error in rsqrt +1? `docs/ttsim_phase2b_plan.md`
26. Why is a library switch that removes one code path a strong test of a hypothesis, and why
    must the 16-bit runs with and without it be bit-identical? `docs/ttsim_phase3b_plan.md`
27. How do you run your own kernel from the ttnn wheel without building tt-metal?
    `notebooks/ttsim_phase3c_spike.ipynb`
28. How did you separate the accumulation across tiles from the reduction within one tile?
    `docs/ttsim_phase3c_plan.md`, `results/ttsim/phase3c.txt`
29. What can a simulator result not tell you about the hardware?

### Readiness questions from the study guide, section 8
30. Why can a model that runs on a CPU fail or slow down after compilation to an accelerator?
31. Draw the data path for RMSNorm on a Tensix core: where data is stored, moved, synchronized
    and computed. `kernels/ttsim/reduce/`
32. How do you tell compute-, memory-, host-, launch- or communication-bound behaviour apart
    with evidence? `week_6/`
33. Describe one correctness failure you found, how you narrowed it down and how you prevent
    regression.
34. Present one optimization that improved the objective without hiding quality loss or
    measurement caveats.
