# Nedelja 7: RMSNorm u jednom kernelu

Jedna izmena modela SmolLM2-135M (revizija `93efa2f0…`) na Colab Tesla T4; torch 2.14.1+cu130, transformers 5.27.1.

## Rezultat

| eager, batch 1 | kernela po decode koraku | ITL p50, ms | kraći |
|---|---|---|---|
| FP32 | 1 157 → 852 | 31,0 → 26,4 | **14,9%** |
| FP16 | 1 281 → 854 | 33,1 → 26,1 | **21,2%** |

Kvalitet prolazi nepromenjene tolerancije. Prag za uspeh bio je 15% u FP32, pa je ishod **nerazrešeno**, a izmena se zadržava uslovno, iza prekidača. Ceo izveštaj: `Optimizacija_izvestaj.md`. Za učenje: `Sedma_nedelja_optimizacija.ipynb` i `Sazetak_za_svesku.md`.

## Upotreba

```python
import norma
norma.postavi("fused")            # za ceo proces
norma.postavi("original")         # podrazumevano: funkcija iz biblioteke
with norma.verzija("fused"): ...  # samo u bloku
```

Uz `torch.compile` svaka verzija mora da se kompajlira posebno: kompajlirana funkcija ne primećuje promenu prekidača.

## Pokretanje na Colabu

Zip ide u `My Drive/accel_study/`, pored `week_5/`. Raspakuje se u `week_7/`. Referenca se samo čita iz `../week_5/referenca`.

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/accel_study
!unzip -o -q week_7.zip
%cd week_7
!pip install -q -r requirements.txt
!python zakljucaj.py ../week_5/referenca
!python -m pytest -q test_norma.py test_tacnost.py test_regresija.py
!W7_NORMA=fused python -m pytest -q test_model.py
!W7_NORMA=fused W5_DTYPE=fp16 python -m pytest -q test_model.py
!python o3_model.py       # kvalitet, pre brzine
!python o4_brzina.py      # oko 8 minuta
!python o5_merenje.py     # oko 8 minuta
```

Bez GPU-a se T4 skripte preskaču. `--proba` proverava kod skripti `o2_put.py`, `o3_model.py`, `o4_brzina.py` i `o5_merenje.py` na maloj nasumičnoj verziji; ako `referenca_proba/` ne postoji, prvo `python referenca.py --proba`.

## Fajlovi

| fajl | uloga | izlaz sa T4 |
|---|---|---|
| `norma.py` | **izmena i prekidač** | – |
| `mutanti.py`, `tacnost.py` | namerno pogrešne norme; granice greške prema FP64 | – |
| `test_norma.py`, `test_tacnost.py` | prekidač; tačnost same norme (i 19 453 u FP16) i mutanti | `o3_testovi.txt` |
| `test_regresija.py` | trajne kapije: broj kernela i dtype težina | `o6_regresija.txt` |
| `test_model.py` | testovi iz Nedelje 5; promenjena je samo putanja reference | `o3_testovi.txt` |
| `o1_primer.py` | bajtovi i pozivi jedne norme | – |
| `o2_primer.py`, `o2_put.py` | put poziva; broj kernela | `o2_put.txt` |
| `o3_primer.py`, `o3_model.py` | koja provera vidi koju grešku; ceo model | `o3_model.txt` |
| `o4_primer.py`, `o4_brzina.py` | TTFT, ITL, E2E; host i GPU | `o4_brzina.txt`, `o4_ttft_raspodela.txt` |
| `o5_primer.py`, `o5_merenje.py` | compile i prefill | `o5_merenje.txt` |
| `o6_primer.py` | zašto vreme nije dobra trajna kapija | – |
| `bench.py`, `cilj.py`, `trace_map.py`, `host_alat.py`, `o2_alat.py`, `metrika.py`, `metrike_t.py`, `referenca.py`, `zakljucaj.py`, `test_bench.py`, `test_cilj.py`, `test_metrika.py` | iz Nedelja 5 i 6, bez izmena | – |
| `conftest.py` | kao u Nedelji 6, uz izbor verzije preko `W7_NORMA` | – |

Izlazi su u `t4_rezultati/`.

## Ograničenja

- Broj kernela (852 / 854) važi za zakucane verzije. Posle nadogradnje ga treba ponovo utvrditi.
- Provera modela u FP16 **ne vidi** izostavljen `eps`. Hvataju ga `test_tacnost.py` i provera modela u FP32.
- TTFT za FP32, batch 4, ima dva stanja; uzrok nije utvrđen.
- Host se menja između sesija. Važe samo odnosi iz istog, naizmeničnog merenja.
- `o5_merenje.py`: GPU kolona u delu compile nije merena naizmenično i ne služi za poređenje verzija.
