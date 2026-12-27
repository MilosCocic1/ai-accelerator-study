# Nedelja 8: Portfolio + priča za intervju

Nedelja je jedan samostalan projekat: [**rmsnorm-oracle**](https://github.com/MilosCocic1/rmsnorm-oracle). RMSNorm u modelu SmolLM2-135M na Colab Tesla T4 (torch 2.14.1+cu130, transformers 5.27.1) i tačnost Tenstorrent operatora `ttnn.rms_norm` na simulatoru ttsim (ttnn 0.72.0, Wormhole). Kod, testovi, rezultati i uputstva za pokretanje su u tom repou. Ovde su izveštaj, priča za intervju, uloge i materijal za učenje.

## Rezultat

| | rezultat | izvor u `rmsnorm-oracle` |
|---|---|---|
| kerneli po normi | 6 (FP32) / 8 (FP16) → 1 | `results/t4/kernel_count_tests.txt` |
| ITL eager, batch 1, FP32 | 35,04 → 29,41 ms, **−16,1%**: success (prag 15%, zapisan pre merenja) | `results/t4/latency.txt` |
| ITL eager, batch 1, FP16 | 39,22 → 31,50 ms, −19,7% | `results/t4/latency.txt` |
| `torch.compile` | razlika +0,7% / −0,1%: supported (±5%) | `results/t4/latency.txt` |
| kvalitet | sva 4 slučaja u tolerancijama; 19/19 GPU testova; kontrola 0,4–0,7% | `results/t4/latency.json`, `gpu_tests.xml` |
| ttsim, FP32 dest | gain greška oko +1,4%, locirana u akumulaciju tekućeg zbira između tile-ova u `reduce_tile` (sopstveni kerneli; model commit-ovan pre run-a pogađa 184 od 192 tokena) | `results/ttsim/phase3c.txt` |

Sve T4 brojke su **ponovo izmerene** kodom iz repoa, po preregistraciji commit-ovanoj pre merenja (`docs/preregistration.md`, commit `213e905`). U Nedelji 7, ranijim kodom i u drugoj sesiji, isti efekat je bio 14,9%; zato je pošten opis „blizu 15%", a ne „16% brže".

## Fajlovi

| fajl | jezik | uloga |
|---|---|---|
| `Technical_report.md` | engleski | izveštaj od 2–3 strane po šablonu iz odeljka 8 vodiča |
| `Interview_story.md` | engleski | priča od 60 s i od 5 min; 34 pitanja sa fajlom dokaza (odgovori dolaze posle pripreme) |
| `Uloge.md` | srpski | 4 uloge iz pravih oglasa (odeljak 9): dokazi i nedostaci |
| `Osma_nedelja_portfolio.ipynb` | srpski | podsetnik: oblasti, primeri, odluke sa ispravkama, sažeci, nedoumice, čeklista |
| `Sazetak_za_svesku.md` | srpski | svih 8 nedelja sa pitanjima za samoproveru |

## Notebook u Colabu

Notebook radi na CPU-u i nema T4 ćelija; brojevi su iz commit-ovanih fajlova u `rmsnorm-oracle`.

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/accel_study/week_8
# File -> Open notebook -> Osma_nedelja_portfolio.ipynb, pa Runtime -> Run all
```

Testovi i reprodukcija projekta su u README-u repoa `rmsnorm-oracle` (CPU testovi, CPU referenca, jedna T4 sesija, ttsim notebook-ovi).

## Ograničenja

- Jedan GPU, jedan model, batch 1, jedna sesija; apsolutna vremena se menjaju između Colab sesija.
- H3 FP32: takt se razlikovao među varijantama, pa jednako vreme u compile režimu ne dokazuje jednak trošak.
- ttsim meri samo tačnost, ne vreme; nalaz o akumulaciji važi za simulator, a silicijum nije testiran.
- Odgovori na pitanja iz `Interview_story.md` još nisu upisani.

## Šta sledi

1. Priprema za intervju: svih 8 nedelja kroz `Sazetak_za_svesku.md`, pa banka pitanja jedno po jedno; odgovori ulaze kao poseban commit.
2. C++ dokaz: mali doprinos u tt-metal u normalizaciji ili redukciji.
3. Prijava na najbližu ulogu (`Uloge.md`, uloga 1).
