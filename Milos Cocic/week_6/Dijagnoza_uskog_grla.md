# Dijagnoza uskog grla: SmolLM2-135M na Tesla T4

**Zaključak.** Decode (vreme po tokenu) ograničava **host**, i u eager i u compile režimu za batch 1. FP32 prefill za batch 4 ograničava **GPU**, pretežno matmul. Za Nedelju 7 predlaže se jedna izmena: RMSNorm u jednom kernelu.

**Cilj i opterećenje.** Interaktivno: TTFT i ITL, batch 1. Protok: tokeni/s, batch 4 i 8. Ulaz 256, izlaz 32 tokena, jedan GPU.
**Verzije.** Model `93efa2f0…`, torch 2.14.1+cu130, transformers 5.27.1, Colab T4 (limit 70 W), 19.12.2026.
**Kvalitet** (pre svakog merenja): perplexity kroz decode odstupa −3,4e-07 (FP32) i −8,5e-05 (FP16); CUDA Graph i compile daju izlaz u tolerancijama iz Nedelje 5.

## Baseline (eager, p50 / p90)

| | TTFT ms | ITL ms | decode tok/s |
|---|---|---|---|
| FP32, batch 1 | 43,1 / 63,1 | 36,6 / 52,4 | 24,7 |
| FP16, batch 1 | 42,8 / 53,8 | 39,1 / 51,7 | 23,7 |
| FP32, batch 4 | 103,9 / 125,6 | 38,0 / 53,1 | 97,2 |
| FP32, batch 8 | 188,5 / 209,4 | 37,8 / 53,5 | 194,0 |
| FP16, batch 8 | 56,8 / 71,2 | 39,5 / 55,9 | 186,2 |

Uzorkovanje takta je u polovini rundi podiglo ITL za 4–9%; bez njega je za batch 1 34,9 ms (FP32) i 37,2 ms (FP16). TTFT je 3,6% zahteva za batch 1.

## Klasifikacija po režimu

GPU udeo = vreme istog koraka kroz CUDA Graph / stvarno trajanje. Pragovi zapisani unapred: ispod 50% host, iznad 80% GPU.

| režim | GPU / trajanje, ms | udeo | klasa |
|---|---|---|---|
| decode eager, FP32, batch 1 / 4 / 8 | 6,7/42,4 · 9,1/43,3 · 11,7/59,9 | 16 / 21 / 19% | host |
| decode eager, FP16, batch 1 / 4 / 8 | 5,3/55,6 · 5,9/46,0 · 6,3/46,0 | 9 / 13 / 14% | host |
| decode compile, batch 1, FP32 / FP16 | 5,7/13,6 · 4,6/14,0 | 42 / 33% | host, manja rezerva |
| prefill eager, FP32, batch 1 / 4 / 8 | 22,9/36,0 · 73,3/75,0 · 150,0/151,3 | 64 / 98 / 99% | mešovito / GPU / GPU |
| prefill eager, FP16, batch 1 / 4 / 8 | 9,4/48,2 · 23,7/53,4 · 48,2/63,5 | 20 / 44 / 76% | host / host / mešovito |

Host se između sesija menjao (korak za batch 1: 27,6–42,4 ms). Sa najbržim hostom udeo za decode eager FP32 bio bi 24% (batch 1) i oko 42% (batch 8): klasa ostaje ista, ali je za batch 8 rezerva mala.

## Hipoteze

| | ishod | dokaz | ograda |
|---|---|---|---|
| **H1** decode ograničen hostom | **potvrđena** | GPU udeo 9–21% (eager), 33–42% (compile) | compile samo batch 1 |
| **H2** FP32 prefill, batch 4, compute-bound | **potvrđena, uz ogradu** | takt 1,75× viši → vreme 1,57× kraće (osetljivost −0,81); veliki matmul na 81–85% plafona | matmul je ~73% koraka; ostatak nije čisto računanje |
| **H3** RMSNorm je značajan deo host vremena | **potvrđena** | bez njega host kraći 25% (FP32) i 31% (FP16); prag 15% | važi za eager |
| **H4** veći zbir kernela u compile-u zbog nižeg takta | **podržana** | isti matmul na 900 MHz: odnos 0,994; ceo zbir 0,912 | odnos 1,40 iz Nedelje 5 nije ponovljen (sada 1,07) |

**Merilo je provereno:** osetljivost na takt je −1,03 za matmul 4096 i 0,01 za sabiranje u DRAM-u.

## Predlog za Nedelju 7: RMSNorm u jednom kernelu (eager, `F.rms_norm`)

- **Zašto:** napada izmeren uzrok (H3) i menja jednu stvar. Compile + statički keš ima veći dobitak (korak 2,7× kraći), ali je već izmeren; da je cilj samo brzina, on bi bio prvi izbor.
- **Predviđanje (FP32, batch 1):** 1 157 → 852 kernela; ITL **1,15–1,27×** kraći. Gornja vrednost: 305 poziva × 18,9 µs ≈ 5,8 ms od 27,2 ms.
- **Rizik:** u FP16 se kvadrira element 19 453 (≈ 3,8·10⁸, a FP16 max je 65 504); `eps` mora biti isti kao u modelu; nije provereno da se operacija na T4 zaista spaja; uz compile verovatno nema dobitka.
- **Moraju da prođu:** testovi modela iz Nedelje 5 u FP32 i FP16, logiti i perplexity kroz prefill **i** decode u neizmenjenim tolerancijama, ulaz sa 19 453 u FP16.
- **Uspeh:** ITL kraći bar 15%. **Neuspeh:** ispod 10% ili pad kvaliteta. Između je nerazrešeno.

## Nije izmereno

Pun ITL i batch 4/8 u compile režimu; GPU udeo prefill-a u compile režimu; uzrok p90 ≈ 1,4× p50; tačna raspodela host vremena (Python biblioteke je između ~7% i ~38%); zašto je projekcija 576 → 192 na 57% plafona; hardverski brojači (nisu dostupni na Colabu).
