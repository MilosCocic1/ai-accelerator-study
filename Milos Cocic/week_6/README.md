# Nedelja 6: dijagnoza uskog grla

SmolLM2-135M (revizija `93efa2f0…`) na Colab Tesla T4; torch 2.14.1+cu130, transformers 5.27.1. Ovde se ništa ne optimizuje.

## Rezultat

| hipoteza | ishod | glavni dokaz |
|---|---|---|
| H1: decode ograničen hostom | potvrđena | GPU udeo 9–21% (eager), 33–42% (compile, batch 1) |
| H2: FP32 prefill, batch 4, compute-bound | potvrđena, uz ogradu | osetljivost na takt −0,81; veliki matmul na 81–85% plafona |
| H3: RMSNorm značajan deo host vremena | potvrđena | bez njega host kraći 25% (FP32), 31% (FP16) |
| H4: veći zbir kernela u compile-u zbog nižeg takta | podržana | isti matmul na 900 MHz: odnos 0,994 |

Ceo izveštaj: `Dijagnoza_uskog_grla.md`. Za učenje: `Sesta_nedelja_dijagnoza_uskog_grla.ipynb` i `Sazetak_za_svesku.md`.

## Fajlovi

| fajl | uloga | izlaz sa T4 |
|---|---|---|
| `cilj.py`, `o1_primer.py`, `o1_cilj.py` | TTFT, ITL, E2E, protok; kvalitet i kroz decode | `t4_rezultati/o1_cilj.txt` |
| `o2_primer.py`, `o2_broj_op.py`, `o2_ko_ceka.py` | host naspram GPU-a (CUDA Graph) | `t4_rezultati/o2_ko_ceka.txt` |
| `roofline.py`, `o3_primer.py`, `o3_takt.py` | osetljivost na takt, roofline po obliku | `t4_rezultati/o3_takt.txt`, `o3_roofline.txt` |
| `host_alat.py`, `o4_primer.py`, `o4_host.py` | ceo model / bez RMSNorm-a / samo operatori | `t4_rezultati/o4_host.txt` |
| `o5_primer.py`, `o5_compile.py` | eager i compile × slobodan i zaključan takt; decode u compile režimu | `t4_rezultati/o5_compile.txt` |
| `o6_rang.py` | koliko bi kandidati doneli celom zahtevu (račun) | – |
| `o2_alat.py` | zajedničko: model, omotač keša, CUDA Graph, takt | – |
| `test_cilj.py`, `test_roofline.py`, `test_host.py` | testovi novih alata | – |
| `bench.py`, `trace_map.py`, `metrika.py`, `metrike_t.py`, `referenca.py`, `zakljucaj.py`, `conftest.py`, `test_bench.py`, `test_metrika.py` | iz Nedelje 5, bez izmena | – |

## Pokretanje na Colabu

Zip se raspakuje u `My Drive/accel_study/`, pored `week_5/`. Referenca se čita iz `../week_5/referenca` i ne menja se.

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/accel_study
!unzip -o -q week_6.zip
%cd week_6
!pip install -q -r requirements.txt
!python zakljucaj.py ../week_5/referenca
!python -m pytest -q
```

Zatim bilo koja `o?_*.py` skripta. Bez GPU-a se T4 skripte preskaču; `--proba` proverava kod na CPU-u.

## Sirov profil

Trace fajlovi su ostali na Drive-u, u `week_6/`, i nisu u zip-u; ovde je njihov sažetak (`t4_rezultati/`). Za arhiviranje:

```python
!mkdir -p profil && for f in o2_trace_decode_*.json o3_trace_prefill.json o5_trace_*_900.json; do gzip -c $f > profil/$f.gz; done; ls -lh profil
```

## Ograničenja

- `o1_cilj.py` uzorkuje takt u svakoj drugoj rundi i time diže ITL 4–9%. Za apsolutni ITL koristiti kolonu „bez njega".
- Uzorkovanje steka u `o4_host.py` pogrešno pripisuje vreme operatora `*` sledećoj funkciji (`test_host.py`). Ne koristiti za zaključke.
- „Kod biblioteke" u `o4_host.py` je donja granica; gornja je oko 38%.
- U `o2_ko_ceka.py` se naizmenično mere samo eager i graf unutar reda. Host između sesija varira (korak 27,6–42,4 ms).
- Compile decode je meren samo za batch 1 i keš od 320 mesta, bez `argmax`-a i prenosa tokena.
- Hardverski brojači na Colabu nisu dostupni.

## Izbor za Nedelju 7 (zapisano 19.12.2026, pre ikakve izmene)

**B: RMSNorm u jednom kernelu (`F.rms_norm`), eager.** Menja se samo to.

- Predviđanje (FP32, batch 1): 1 157 → 852 kernela po decode koraku; ITL 1,15–1,27× kraći, mereno naizmenično u istom pokretanju.
- Uspeh: ITL kraći bar 15% i kvalitet prolazi. Nerazrešeno: 10–15%. Neuspeh: ispod 10%, ili logiti/perplexity (prefill i decode) van tolerancija iz Nedelje 5.
- Ako kernela nije oko 852, operacija se nije spojila i predviđanje nije testirano.
- Prvi test: FP16 ulaz sa elementom 19 453 (kvadrat prelazi FP16 max); `eps` proslediti iz modela.
