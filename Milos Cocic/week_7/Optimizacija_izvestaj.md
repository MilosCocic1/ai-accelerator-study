# Optimizacija: RMSNorm u jednom kernelu (SmolLM2-135M, Tesla T4)

**Zaključak.** Zamena šest malih kernela jednim (`F.rms_norm`) skraćuje ITL za **14,9%** u FP32 i **21,2%** u FP16 (eager, batch 1), uz kvalitet u nepromenjenim tolerancijama. Zapisani prag za uspeh bio je 15% u FP32, pa je ishod **nerazrešeno**. Odluka: izmena se zadržava **uslovno**, iza prekidača; stara verzija ostaje podrazumevana.

**Uslovi.** Model `93efa2f0…`, torch 2.14.1+cu130, transformers 5.27.1, Colab T4 (limit 70 W), 20.12.2026. Ulaz 256, izlaz 32 tokena, 30 zahteva po verziji, verzije naizmenično u istom pokretanju.

## Hipoteza i predviđanje (zapisano 19.12.2026, pre izmene)

Decode čeka host, a RMSNorm nosi 25% host vremena (FP32). Manje poziva treba da skrati ITL. Predviđeno: 1 157 → 852 kernela i ITL 1,15–1,27× kraći (FP32, batch 1). Uspeh je ITL kraći bar 15%, neuspeh ispod 10% ili kvalitet van tolerancija, a između je nerazrešeno.

## Diff

```diff
-    input_dtype = hidden_states.dtype
-    hidden_states = hidden_states.to(torch.float32)
-    variance = hidden_states.pow(2).mean(-1, keepdim=True)
-    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
-    return self.weight * hidden_states.to(input_dtype)
+    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.weight, self.variance_epsilon)
```

Prekidač: `norma.postavi("fused")` / `norma.postavi("original")`. Važi za svih 61 normi.

## Kvalitet (prema zaključanoj CPU referenci, tolerancije iz Nedelje 5)

| | tolerancija FP32 / FP16 | FP32 original → fused | FP16 original → fused |
|---|---|---|---|
| najgori sloj | 2e-05 / 3e-02 | 1,6e-06 → 1,7e-06 | 2,6e-03 → 3,8e-03 |
| najgori kanal | 2e-05 / 3e-02 | 5,6e-06 → 5,5e-06 | 8,1e-03 → 1,3e-02 |
| logiti | 2e-05 / 3e-02 | 1,2e-06 → 1,2e-06 | 1,9e-03 → 1,7e-03 |
| perplexity, prefill | 1e-05 / 5e-03 | −1,2e-07 → −1,3e-07 | −7,4e-05 → −3,6e-05 |
| perplexity, decode | 1e-05 / 5e-03 | −3,4e-07 → −3,7e-07 | −8,5e-05 → −3,5e-04 |

Sve prolazi. U FP16 su najgori sloj i kanal ~1,5× lošiji; uzrok nije utvrđen. Ulaz sa elementom 19 453 u FP16 daje grešku 2,1e-04, dakle kernel akumulira u FP32.

## Brzina (eager, p50 / p90, ms)

| | ITL original | ITL fused | p50 kraći | E2E original → fused (p50) |
|---|---|---|---|---|
| **FP32, batch 1** | 31,0 / 41,9 | 26,4 / 37,0 | **14,9%** | 1 013 → 869 (14,2%) |
| FP16, batch 1 | 33,1 / 43,4 | 26,1 / 35,9 | 21,2% | 1 084 → 855 (21,2%) |
| FP32, batch 4 | 32,4 / 46,6 | 27,3 / 37,2 | 15,6% | 1 130 → 958 (15,2%) |
| FP16, batch 4 | 34,1 / 45,9 | 26,8 / 36,9 | 21,4% | 1 113 → 890 (20,0%) |

Odnos po rundama, batch 1: FP32 1,169× [p10 1,135; p90 1,200], FP16 1,273× [1,234; 1,324]. Kontrola (original prema sebi): 1,000× i 0,997×.

## Profil pre i posle (decode korak, batch 1)

| | kernela | host ms | GPU ms (CUDA Graph) | GPU udeo |
|---|---|---|---|---|
| FP32 | 1 157 → 852 | 32,1 → 27,7 | 6,74 → 6,08 | 21% → 22% |
| FP16 | 1 281 → 854 | 32,9 → 25,8 | 5,19 → 4,16 | 16% → 16% |

## Hipoteze

| | ishod | dokaz |
|---|---|---|
| H5 jedan kernel po normi | potvrđena | 852 i 854 kernela, kao što je predviđeno |
| H6 ušteda je na hostu | potvrđena | FP32: host −4,39 ms, GPU −0,66 ms |
| H7 dobitak je veći u FP16 | potvrđena | 1,273× naspram 1,169×; opsezi se ne preklapaju |
| H8 uz compile skoro ništa | stoji | 602 i 602 kernela; 1,011×, a kontrola 1,007× |
| H9 FP32 prefill, batch 4, najviše 5% | stoji | trajanje kraće 3,2% |

Dobitak prati to ko se čeka: prefill je kraći 3,2% (FP32, batch 4, čeka se GPU), a 29,7% (FP16, batch 1, čeka se host).

**Predviđanje i merenje.** Broj kernela je pogođen tačno. ITL je pri dnu opsega (1,169×). Po uklonjenom pozivu ušteđeno je 14,4 µs (FP32), a račun je uzeo 18,9 µs. Verovatno je preostali poziv skuplji od prosečnog; to nije mereno.

## Odluka: uslovno zadržati

- **Koristiti** u eager režimu kad se čeka host, pre svega za FP16.
- **Ne očekivati dobitak** uz `torch.compile`, ni u FP32 prefill-u za veći batch.
- Original ostaje podrazumevan, jer prag nije dostignut. Merenje nije ponavljano da bi broj prešao prag.

## Ograničenja

- Jedan GPU, jedan model, jedna sesija po merenju; ulaz 256 tokena. Brzina nije merena za batch 8.
- TTFT za FP32, batch 4, ima dva stanja (oko 72–88 i 96–126 ms), pa se procenat ne navodi. Uzrok nije utvrđen; sumnja se na takt.
- Prekidač ne deluje na već kompajliranu funkciju: svaka verzija traži svoju kompilaciju.
- Težine norme moraju imati dtype modela, inače fuzija nestaje uz samo jedno upozorenje.
- Compile + statički keš skraćuje isti korak na ~14 ms. Ako je cilj samo brzina, to je veći dobitak.
