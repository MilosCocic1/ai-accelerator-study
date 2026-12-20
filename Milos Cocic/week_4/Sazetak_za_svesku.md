# Nedelja 4: sažetak za svesku

## Najvažnije

**1. Redukcija**
- Stablo: isti rad (N − 1), log2(N) koraka, obično manja greška.
- Nivoi: nit (registri) → warp (`shfl`) → CTA (shared, 4 B po warpu) → novi launch.
- `add = (el/niti − 1) + 5 + log2(W)`, `shfl = 5 + log2(W)` po redukciji.
- Spaja se **stanje**, ne rezultat: za prosek (suma, broj); deli se jednom, na kraju.

**2. Stabilan softmax**
- `y = e^(x−m) / Σ e^(x−m)`, m = max. Pomeraj čuva opseg, ne tačnost.
- Relativna greška ≤ (n + 2 + |z_j| + Σ g_i|z_i|)·u, uz exp tačan do u.
- Akumulator u FP32: FP16 suma jedinica zastane na 2048, bez nan-a.

**3. Brojanje prolaza**
- Vreme ≈ prolazi × veličina / protok (T4: ~238 GB/s; 64 MiB = 0,28 ms).
- Redukcija = 1 prolaz, elementwise = 2. Naivni softmax 8, fused 2.
- Fiksna cena kernela ~3,2 µs: kod malih matrica odlučuje broj kernela.

**4. Nelinearne funkcije**
- `e^z = 2^(z·log2 e)`: greška raste sa |z| (do ~64 u za `tl.exp`; `torch.exp` ~2,4 u).
- `.ftz`: subnormalni broj → 0. Vidi se samo na hardveru.
- 1 + erf → `erfc`: malu razliku ne oduzimaj, nego je računaj direktno.

**5. Normalizacija**
- E[x²] − E[x]² ne koristiti. Prvo srednja vrednost, pa kvadrati odstupanja.
- Rep vratiti na neutralni element pre **svake** redukcije.
- σ_izlaz = σ / √(σ² + eps). `eps` čuva od 0/0 i od pojačavanja šuma.
- RMSNorm ima jednu redukciju manje, ali na T4 isto vreme: oba imaju 2 prolaza.

**6. Online softmax**
- Stanje (m, s); spajanje: `s = s₁·e^(m₁−m) + s₂·e^(m₂−m)`.
- Prolazi: klasičan u tile-ovima 4, online 3, fused 2.
- Uzak red (do ~8 KiB): drugo čitanje dolazi iz keša, pa online ≈ fused. Širok red: ~1,4× sporiji.
- Tile koji je ceo −∞ daje nan ako max nije ograničen na konačan broj.

**7. Testiranje**
- Granica (zdrava) + median (osetljiv) + test samog orakla.
- Najekstremniji ulaz nije uvek najjači test: one-hot izlaz krije grešku.
- Proveru računaj preciznije od koda. Preživeli mutant: slab test ili ekvivalentan mutant?

## Brojevi sa mog T4

| poređenje | izmereno | idealno |
|---|---|---|
| softmax naivno / fused | 3,79× | 4× |
| LayerNorm naivno / fused | 3,81× | 4× |
| širok red: torch / online | 1,28× | 1,33× |
| online / fused, red 4 / 16 / 64 KiB | 0,99 / 1,26 / 1,41× | 1,5× bez keša |
| F.layer_norm / Triton | 1,40× | – |
| LayerNorm / RMSNorm | 1,00× | 1× |

## Pitanja za samoproveru

1. Koliko `add` i `shfl` instrukcija ima redukcija sa BLOCK = 2048 i 4 warpa?
2. Zašto prosek proseka nije tačan i kada slučajno jeste?
3. Zašto oduzimanje max-a ne sprečava da FP16 softmax bude 24× pogrešan?
4. Koliko prolaza ima `y = (x − mean) * 2`, napisano kao tri operacije? A fused?
5. Matrica 8192 × 8192 FP32: koliko traje fused softmax na T4?
6. Zašto je `tl.exp(-80)` manje tačan od `tl.exp(-1)`, i zašto to softmax-u ne smeta?
7. Koja formula zamenjuje `1 + erf(t)` za veliko negativno t?
8. Kolika je izlazna σ LayerNorm-a ako je σ ulaza jednaka √eps?
9. Spoji stanja (3; 2,0) i (1; 4,0). Koliko je (m, s)?
10. Zašto fused kernel nema problem sa tile-om od samih −∞, a online ima?
11. Zašto RMSNorm na T4 nije brži od LayerNorm-a?
12. Mutant je preživeo. Koje dve mogućnosti proveravaš?

<details><summary>Odgovori</summary>

1. 2048/(32·4) = 16 el/niti: add = 15 + 5 + 2 = 22, shfl = 7.
2. Blokovi nemaju istu težinu; tačan je kad su svi blokovi iste veličine (ili proseci slučajno isti).
3. Štiti `exp` od overflow-a, ali FP16 suma i dalje zastane na 2048.
4. mean 1 + sub 2 + mul 2 = 5; fused 2.
5. 256 MiB po prolazu = 1,13 ms; 2 prolaza ≈ 2,3 ms.
6. Greška proizvoda z·log2e raste sa |z|; element sa z = −80 je reda 10⁻³⁵, pa ne utiče na rezultat.
7. `erfc(−t)`.
8. σ/√(σ² + σ²) = 0,707.
9. m = 3, s = 2,0 + 4,0·e^(−2) ≈ 2,54.
10. Fused računa max celog reda, koji je konačan čim postoji jedan validan element; online računa max svakog tile-a posebno.
11. Usko grlo je DRAM, a oba imaju 2 prolaza. Dodatna redukcija je u registrima.
12. Test je slab, ili je mutant ekvivalentan (ponašanje se nije promenilo).

</details>
