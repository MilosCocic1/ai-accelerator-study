# AI zadatak, Nedelja 2: kod → launch → operacija na uređaju

Postojeći kod se **ne menja**. Spolja se pokreće pod `torch.profiler`-om, a iz Chrome trace-a se automatski rekonstruiše lanac

```
record_function oznaka → aten operator → CUDA runtime poziv → kernel / kopija na GPU-u
```

i iz istog trace-a se popunjava checklista za merenje (zauzetost GPU-a, praznine, sinhronizacije, DtoH/HtoD kopije, hipoteza o režimu).

| Fajl | Šta je |
|---|---|
| `trace_map.py` | analiza trace-a (čist Python) + `profile_callable` (torch + CUDA) |
| `test_trace_map.py` | 18 testova na sintetičkim trace-ovima u formatu `export_chrome_trace` |

## Pokretanje u Colabu (Runtime → Change runtime type → T4 GPU)

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/accel_study/week_2/ai_task

!python -m pytest -q test_trace_map.py          # očekivano: 18 passed
```

Mapiranje primera iz Oblasti 6, bez izmene funkcije `korak`:

```python
import torch
from torch.profiler import record_function
from trace_map import profile_callable

a = torch.randn(1024, 1024, device="cuda"); b = torch.randn(1024, 1024, device="cuda")
x = torch.rand(2**20, device="cuda")

def korak():                                   # "postojeći kod" koji samo posmatramo
    with record_function("1_matmul"):    c = a @ b
    with record_function("2_pointwise"): y = x.cos().cos()
    with record_function("3_item"):      s = y.sum().item()
    return c, s

rows, summary, report = profile_callable(korak, warmup=5, steps=5, trace_path="trace_korak.json")
print(report)
```

Postojeći trace (npr. od kolege) se analizira i bez GPU-a:

```python
!python trace_map.py trace_korak.json
```

## Šta je testirano, a šta ne

- **Testirano** (18 testova): učitavanje trace-a, povezivanje launch ↔ kernel preko `correlation`, pronalaženje operatora i oznake po ugnježdavanju na istoj niti, varijante launch poziva (`cudaLaunchKernel`, `cudaLaunchKernelExC`, `cuLaunchKernel`), DtoH kopija iz `.item()` i sinhronizacija, zauzetost GPU-a kao unija intervala preko više streamova, praznine po streamu, hipoteza overhead/GPU-bound, checklista i ispis.
- **Nije testirano:** `profile_callable` i pravi T4 trace. Testovi koriste sintetičke trace-ove napravljene po dokumentovanom formatu, a imena kernela u njima su izmišljena. Imena kategorija i polja u pravom trace-u mogu da zavise od verzije PyTorch-a. Ako mapiranje na T4 pokaže redove sa `-` u kolonama `runtime`/`op`, pogledati `n_unmapped` u izveštaju i sirovi trace.
- **Hipoteza o režimu je samo hipoteza.** Potvrđuje se jednim eksperimentom sa jednom promenom (npr. CUDA Graphs za overhead), a GPU-bound kerneli se dalje klasifikuju roofline-om (Oblast 3).
