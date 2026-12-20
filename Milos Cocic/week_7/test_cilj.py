import pytest
from cilj import zahtev, zbirno


def test_rucno_izracunat_zahtev():
    z = zahtev(10.0, [10.5, 10.6, 10.8])
    assert z["ttft"] == pytest.approx(500) and z["itl"] == pytest.approx([100, 200]) and z["e2e"] == pytest.approx(800)


def test_prefill_ne_ulazi_u_itl():                          # spor prefill ne sme da promeni ITL
    a, b = zahtev(0, [1, 1.1, 1.2]), zahtev(0, [9, 9.1, 9.2])
    assert a["itl"] == pytest.approx(b["itl"]) and a["ttft"] != b["ttft"]


def test_e2e_je_ttft_plus_razmaci():
    z = zahtev(0, [0.3, 0.35, 0.5, 0.51])
    assert z["e2e"] == pytest.approx(z["ttft"] + sum(z["itl"]))


def test_protoci():
    r = zbirno([zahtev(0, [0.1, 0.15, 0.2])] * 5, B=4, S=256)
    assert r["ulaz_tok_s"] == pytest.approx(4 * 256 / 0.1)
    assert r["decode_tok_s"] == pytest.approx(4 * 2 / 0.1)
    assert r["izlaz_tok_s"] == pytest.approx(4 * 3 / 0.2)


def test_protok_je_odnos_zbirova_a_ne_prosek_odnosa():
    r = zbirno([zahtev(0, [0.1, 0.2]), zahtev(0, [0.1, 0.5])], B=1, S=1)
    assert r["decode_tok_s"] == pytest.approx(2 / 0.5)      # prosek odnosa bi dao 6,25


@pytest.mark.parametrize("t", [[1.0], [2.0, 1.0], [-1.0, 1.0]])
def test_lose_oznake(t):
    with pytest.raises(ValueError):
        zahtev(0.0, t)
