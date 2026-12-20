# Nedelja 4: Reductions + nonlinear ops — artefakt

Softmax (fused i online), LayerNorm i RMSNorm u Tritonu, sa poređenjem prema FP64 referenci i PyTorch-u, testovima za ekstremne ulaze i nezgodne dimenzije, granicama greške i merenjem protoka. Rađeno na Colab **Tesla T4** (CC 7.5, 40 SM, limit 70 W), Triton 3.8.0, PyTorch 2.14.1.

## Glavni rezultati (T4, 17–18.12.2026)

Matrica 4096 × 4096 FP32 (64 MiB), osim gde piše drugačije. „Prolaz" je jedno čitanje ili jedan upis cele matrice, pri 238 GB/s.

| šta | rezultat |
|---|---|
| ispravnost | testovi za softmax, online softmax, normalizaciju i granice prolaze na CPU-u (interpreter) i na T4; 23/23 mutanta uhvaćena (CPU) |
| softmax: naivno (5 kernela, 8 prolaza) / fused (1 kernel, 2 prolaza) | **3,79×** (idealno 4×) |
| `torch.softmax` / naš fused | 0,96× (PyTorch je ~4% brži; i on je jedan kernel) |
| širok red 64 × 262 144: `torch.softmax` / online | **1,28×** (4 naspram 3 prolaza, idealno 1,33×) |
| online / fused, kad red staje u oba | 1,26× sporiji (predviđeno 1,5×; deo drugog čitanja dolazi iz keša) |
| online / fused po širini reda (4 → 64 KiB) | 0,99× → 1,02× → 1,26× → 1,39× → **1,41×** |
| LayerNorm: naivno (7 kernela, 8 prolaza) / fused | **3,81×** |
| `F.layer_norm` / naš LayerNorm | **1,40×** |
| LayerNorm / RMSNorm | 1,00× (ista dva prolaza, dodatna redukcija je u registrima) |
| tačnost, median | softmax 1,52 u (PyTorch 1,20 u); LayerNorm 1,05 u (1,03 u); RMSNorm 0,63 u (0,54 u) |

## Fajlovi

| fajl | uloga |
|---|---|
| `softmax_triton.py` | `softmax` (red = jedan blok, do 32 768), `softmax_online` (proizvoljna širina), `softmax_naive` |
| `norm_triton.py` | `layer_norm`, `rms_norm` (bez γ i β), `layer_norm_naive` |
| `numerika.py` | matmul modeli iz Nedelje 3 + `softmax_bound`, `norm_bound`, `exp_triton`, tri varijanse, `merge_softmax`, `merge_var` |
| `bench.py` | harness iz Nedelje 3 + `bandwidth`, `report_bw` |
| `trace_map.py` | iz Nedelje 2: kerneli iz Chrome trace-a |
| `test_softmax.py`, `test_online.py`, `test_norm.py` | ivične dimenzije, view/stride, opseg i pomeraj, NaN/±∞, guard band, granica + median |
| `test_softmax_bound.py`, `test_numerika.py`, `test_bench.py` | testovi samog orakla i harness-a |
| `mutate_softmax.py`, `mutate_norm.py`, `mutate_online.py` | mutaciono testiranje, uvek na CPU-u; nominalni kernel ide prvi |
| `o1_ptx.py`, `o3_ptx_softmax.py`, `o4_ptx.py`, `o5_ptx.py`, `o6_ptx.py` | kompajliranje za sm_75 bez GPU-a |
| `o3_t4.py`, `o4_t4.py`, `o5_t4.py` ⚠️ | ispravnost, broj kernela, greška `exp`, subnormalni brojevi |
| `o3_mere.py`, `o6_mere.py` ⚠️ | merenja brzine (ABBA, CUDA Graph, takt po varijanti) |
| `o6_l2.py` ⚠️ | online / fused po širini reda: da li drugo čitanje dolazi iz keša |
| ostali `o*.py` | primeri i provere pitanja (CPU) |
| `t4_rezultati/` | izlazi sa T4 |
| `Cetvrta_nedelja_redukcije_i_nelinearne.ipynb` | notebook-podsetnik |
| `Sazetak_za_svesku.md` | najvažnije + pitanja za samoproveru |

⚠️ = treba GPU. Bez njega se skripta preskače sa porukom, osim `o4_t4.py`, koji tada ide kroz interpreter i ne pokazuje greške hardvera.

## Pokretanje u Colabu

1. Raspakuj ceo folder u `My Drive/accel_study/week_4/`.
2. *Runtime → Change runtime type → T4 GPU*.
3. U ćeliji:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/accel_study/week_4

!python -m pytest -q                                  # 396 testova
!env -u TRITON_INTERPRET python o6_ptx.py             # registri i spill, bez GPU-a
!python o3_t4.py                                      # koliko kernela se pokreće
!python o6_mere.py                                    # završna merenja
!python mutate_online.py                              # mutanti (CPU)
```

Ili otvori notebook i pokreni *Runtime → Run all*.

**Lokalno bez GPU-a:** `pip install torch triton pytest numpy`, pa isto. Testovi sami prelaze na interpreter.

## Kada koji softmax

- red ≤ 32 768: `softmax` (2 prolaza, red u registrima; 32 768 je na granici od 255 registara)
- širi red: `softmax_online` (3 prolaza, 64 registra za BLOCK = 4096, bez obzira na širinu)

## Ograničenja

- Jedan GPU i jedna Colab sesija po merenju. Razlike ispod ~5% nisu proglašene za stvarne.
- Drugo čitanje uskog reda dolazi iz keša (`o6_l2.py`), ali nije razdvojeno da li je to L1 ili L2 (brojači na Colabu nisu dostupni).
- Zašto `F.layer_norm` izgleda kao ~3 prolaza nije provereno.
- Granice su zdrave, ali široke (do ~1000×), zato uz njih ide median provera.
- Online LayerNorm nije napisan kao Triton kernel; spajanje varijansi postoji samo kao referenca (`merge_var`).
- Interpreter ne vidi greške hardvera (`ex2`, `.ftz`). Završna potvrda je uvek na T4.
