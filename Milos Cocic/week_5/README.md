# Nedelja 5: Bring up a real model — artefakt

Model **SmolLM2-135M** podignut na Colab **Tesla T4** (CC 7.5, 40 SM, limit 70 W) kroz PyTorch 2.14.1 + `transformers` 5.27.1: zaključana referenca, poređenje po slojevima, FP32 i FP16, mapa operator → kernel, `torch.compile`, ivični oblici i osnovni baseline.

## Glavni rezultati (T4, 18–19.12.2026)

| šta | rezultat |
|---|---|
| referenca | CPU, FP32; perplexity **21,156044** (40 prozora × 512 tokena, WikiText-2) |
| nezavisna provera | ceo model napisan ručno, u FP64, slaže se sa referencom do 1,8e-06 |
| T4 FP32 | najveća razlika po sloju 1,6e-06; perplexity −0,00001% |
| T4 FP16 | najveća razlika po sloju 2,6e-03; perplexity **−0,0074%**; top-1 isti u 99,69% |
| eager | 1 045 operatora → 1 225 kernela; nema CPU fallback-a; 1 skrivena sinhronizacija |
| `torch.compile` | 1 graf, **0 graph break-ova**, 613 kernela, sinhronizacija nestaje |
| testovi celog modela | 19/19 na T4, i u FP32 i u FP16 |

**Baseline** (S = 256, zid sa sync-om, median, n = 50, varijante naizmenično):

| varijanta | batch 1 | takt | batch 4 | takt |
|---|---|---|---|---|
| FP32 eager | 35,31 ms | 1 305 MHz | 106,13 ms | 795 MHz |
| FP16 eager | 36,66 ms | 1 575 MHz | 36,28 ms | 1 200 MHz |
| FP32 compile | 28,44 ms | 1 035 MHz | 103,04 ms | 780 MHz |
| FP16 compile | **12,50 ms** | 1 448 MHz | **23,03 ms** | 952 MHz |

Decode (eager, batch 1): 38,23 ms po tokenu u FP32, 33,98 ms u FP16.

## Zakucane verzije

| | vrednost |
|---|---|
| model | `HuggingFaceTB/SmolLM2-135M`, revizija `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| težine | SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |
| podaci | `Salesforce/wikitext`, `wikitext-2-raw-v1`, test, revizija `b08601e04326c79dfdd32d625aee71d232d685c3` |
| biblioteke | Python 3.13.18, torch 2.14.1+cu130, transformers 5.27.1, triton 3.8.0, datasets 5.2.0, tokenizers 0.23.3, numpy 2.4.6 |

Referentni ulazi i izlazi su u `referenca/` (`ulazi.pt`, `golden.pt`, `nll.pt`, `meta.json`, oko 27 MB). **Nisu u zip-u**, jer su napravljeni u Colabu i već stoje na Drive-u. Njihove SHA-256 otiske proverava `zakljucaj.py`; zapisani su i u `t4_rezultati/1_provera_i_referenca.txt`.

## Fajlovi

| fajl | uloga |
|---|---|
| `pokreni.py` | pokreće model sa zakucanim verzijama (greedy generisanje) |
| `provera_0.py` | okruženje, GPU, preuzimanje, heš, prvi prolaz |
| `referenca.py`, `zakljucaj.py` | pravljenje reference (ne prepisuje postojeću bez `--ponovo`) i provera otisaka |
| `metrika.py`, `metrike_t.py` | perplexity; razlika tenzora (ukupno, po tokenu, **po kanalu**, PCC) |
| `rucno.py` | ceo model bez `transformers` modela, FP64 |
| `test_model.py`, `test_metrika.py`, `test_bench.py` | testovi modela, metrike i harness-a; `conftest.py` pravi malu verziju kad nema GPU-a |
| `o1_pitanje.py` ⚠️ | zajednička greška reference i implementacije (`rope_theta`) |
| `o2_primer.py`, `o2_vreme.py` ⚠️, `o2_graf.py` ⚠️ | RoPE; vreme jednog sloja; host naspram GPU-a |
| `o3_orakl.py`, `o3_pitanje.py`, `o3_numerika.py` ⚠️, `o3_veliki.py` | slepe tačke mera; FP32/FP16 po slojevima; gde je velika vrednost |
| `o4_mapa.py` ⚠️, `o4_prolazi.py` ⚠️ | mapa celog modela; prolazi `F.layer_norm` po širini reda |
| `o5_compile.py` ⚠️ | graph break-ovi, recompile-ovi, mapa pre i posle |
| `o6_nan.py`, `o6_baseline.py` ⚠️ | NaN kroz masku; baseline |
| `bench.py`, `trace_map.py` | iz Nedelja 2–4, bez izmena |
| `MAPA.md` | mapa operator → kernel, fallback-ovi, graph break-ovi, nerešene rupe |
| `BRINGUP_IZVESTAJ.md` | izveštaj po koracima iz vodiča |
| `Sazetak_za_svesku.md` | opširan sažetak i pitanja za samoproveru |
| `Peta_nedelja_model_bring_up.ipynb` | notebook-podsetnik |
| `t4_rezultati/` | izlazi sa T4 |

⚠️ = treba GPU. Bez njega se skripta preskače sa porukom. Većina ima i `--proba`: mala nasumična verzija na CPU-u.

## Pokretanje u Colabu

1. Zip stavi u `My Drive/accel_study/` (ne u `week_5/`). U njemu je folder `week_5/`, pa se postojeća `referenca/` ne dira.
2. *Runtime → Change runtime type → T4 GPU*.
3. U ćeliji:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/accel_study
!unzip -o -q week_5.zip
%cd week_5
!pip install -q -r requirements.txt

!python zakljucaj.py                              # referenca ista kao zapisana?
!python pokreni.py --dtype fp16 --n 20            # model radi
!python -m pytest -q                              # svi testovi, FP32
!W5_DTYPE=fp16 python -m pytest -q test_model.py  # FP16
!python o6_baseline.py                            # baseline, nekoliko minuta
```

Ako `referenca/` ne postoji: `!python provera_0.py`, `!python referenca.py` (~80 s na CPU-u), `!python zakljucaj.py`.

## Podržano i provereno

- FP32 i FP16, batch 1–8, S = 1–2 048; padding levo i desno **uz `attention_mask`**; prefill i decode sa KV cache-om (eager).
- `torch.compile`: FP32 za batch 1, 2, 4 i S = 64–512; FP16 za batch 1 i 4, S = 256.

## Ograničenja

- **FP16 učitavati sa `dtype=torch.float16`, ne sa `.half()`**: `.half()` pretvara i RoPE frekvencije.
- **Rezerva u FP16 je 3,4×**: jedna vrednost u sloju 12 iznosi 19 453, a maksimum je 65 504. Mereno na jednom prozoru; drugi tekst može biti drugačiji.
- NaN na ulazu pokvari **sve** tokene, i one pre njega (CPU i T4).
- BF16 nije podržan cilj: T4 ga samo emulira.
- Prvi poziv posle `torch.compile` traje 24–128 s za svaku novu klasu oblika.
- Decode u compile režimu, S > 2 048 i padding u compile režimu **nisu provereni**.
- Tolerancija po kanalu postavljena je posle prvog merenja, pa služi za regresiju, a ne kao nezavisan dokaz.
