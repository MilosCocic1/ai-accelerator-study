"""Oblast 2, mali primer: RoPE je rotacija, a skalarni proizvod zavisi samo od RAZLIKE pozicija."""
import cmath
q, k, w = 1 + 2j, 3 - 1j, 0.5                            # jedan par brojeva = jedan kompleksan broj
def skor(pq, pk):                                        # Re(q * conj(k)) = obican skalarni proizvod 2D vektora
    return (q * cmath.exp(1j * w * pq) * (k * cmath.exp(1j * w * pk)).conjugate()).real
print("bez rotacije       ", round((q * k.conjugate()).real, 4))
for pq, pk in [(5, 3), (105, 103), (5, 4), (5, 5)]:
    print(f"pozicije q={pq:3d} k={pk:3d}  razlika {pq - pk}  skor {skor(pq, pk):.4f}")
