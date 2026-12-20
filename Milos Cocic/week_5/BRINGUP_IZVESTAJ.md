# Bring-up izveštaj: SmolLM2-135M na Tesla T4

Nedelja 5, 18–19.12.2026. PyTorch 2.14.1+cu130, transformers 5.27.1, triton 3.8.0. Dokazi: `t4_rezultati/`.

**Zaključak:** model radi na T4 u FP32 i FP16 i slaže se sa referencom u okviru tolerancija zapisanih pre merenja. Ceo se snima u jedan graf. Kod batch 1 eager vreme određuje host, a ne GPU.

## Korak 1: izbor modela
- **Urađeno:** dekoder Llama tipa, 30 slojeva, 134,5 M parametara. Sadrži matmul, attention sa softmax-om, RMSNorm i SiLU. Zakucani su revizija modela, SHA-256 težina, revizija podataka i verzije.
- **Metrika zadatka:** perplexity na WikiText-2, 40 prozora × 512 tokena.
- **Dokaz:** `provera_0.py` prolazi na T4.

## Korak 2: referenca
- **Urađeno:** CPU, FP32, izlaz embedding-a i svih 30 slojeva, NLL svakog tokena. Drugi prolaz je bit-identičan.
- **Dokaz:** perplexity 21,156044. Sopstvena greška (FP32 naspram FP64) je 8,2e-07 posle poslednjeg sloja.
- **Nezavisna provera:** ceo model napisan bez `transformers` modela slaže se do 1,8e-06. Pokriva grešku zajedničku referenci i implementaciji: sa `rope_theta` 10 000 umesto 100 000 poređenje CPU ↔ T4 i dalje daje 1,6e-06, a perplexity ode na 22,51.

## Korak 3: podržan put
- **Urađeno:** PyTorch eager na CUDA, SDPA u Memory-Efficient varijanti. Nema CPU fallback-a.
- **Dokaz:** 1 045 operatora predviđeno i izmereno; 19/19 testova (dužine 1–2 048, batch do 8, padding, KV cache, NaN).

## Korak 4: poređenje numerike

| | po sloju: izmereno / tolerancija | perplexity: razlika / tolerancija |
|---|---|---|
| FP32 | 1,6e-06 / 2e-05 | 1,2e-07 / 1e-05 |
| FP16 | 2,6e-03 / 3e-02 | 7,4e-05 / 5e-03 |

- FP16 greška vidi se već posle sloja 1 (5,6e-04); nijedan sloj nije izdvojen krivac.
- Jedan element (token 0, kanal 507) u slojevima 12–28 dostiže 19 453 i nosi 75–98% kvadrata norme. Zato ukupna relativna greška i PCC nisu dovoljni; dodata je greška po kanalu.

## Korak 5: pregled kompilacije
- **Eager:** 1 225 kernela; matmul nosi 76% GPU vremena pod profilerom, a 804 mala kernela 15%.
- **Compile:** 1 graf, 0 graph break-ova, 613 kernela. Kompilacija: 47 + 65 + 76 s (podrazumevano), 110 + 128 s (`dynamic=True`).

## Korak 6, samo baseline

| S = 256, median | batch 1 | batch 4 |
|---|---|---|
| FP32 eager / compile | 35,31 / 28,44 ms | 106,13 / 103,04 ms |
| FP16 eager / compile | 36,66 / 12,50 ms | 36,28 / 23,03 ms |
| decode, eager, FP32 / FP16 | 38,23 / 33,98 ms po tokenu | – |

Jedan sloj (FP32, batch 1): host šalje 0,976 ms, čisto GPU vreme 0,748 ms, stvarno trajanje 0,992 ms.

## Otvoreno
Split-K (koje projekcije), grana matmul-a u `Blas.cpp`, decode i padding u compile režimu, S > 2 048, FP16 rezerva na drugim tekstovima, zašto je zbir kernela u compile režimu veći.

## Hipoteze za Nedelju 6 (nisu zaključci)

| # | hipoteza | eksperiment koji je može oboriti |
|---|---|---|
| H1 | decode je ograničen hostom | CUDA Graph ili host vreme za S = 1: ako je GPU vreme blizu 38 ms, hipoteza pada |
| H2 | FP32 batch 4 je compute-bound (matmul) | isti rad na drugom taktu: vreme treba da prati takt |
| H3 | `F.rms_norm` umesto 6 operacija smanjuje host vreme u eager režimu | zameniti samo normu; broj kernela treba da padne za 305 |
| H4 | duži zbir kernela u compile režimu dolazi od nižeg takta | uporediti isti matmul kernel u oba režima, uz takt |
