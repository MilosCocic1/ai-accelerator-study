import math
import pytest, torch
import torch.nn.functional as F
from metrika import nll_po_tokenu, perplexity, prozori

V = 97
IDS = torch.randint(0, V, (3, 20), generator=torch.Generator().manual_seed(0))


def test_uniforman_model_daje_V():                        # ne zna nista -> "bira" izmedju V tokena
    assert perplexity([nll_po_tokenu(torch.zeros(3, 20, V), IDS)]) == pytest.approx(V, rel=1e-12)


def test_savrsen_model_daje_1():                          # hvata i pogresan pomeraj za jedno mesto
    z = torch.full((3, 20, V), -100.0)
    z[:, :-1].scatter_(-1, IDS[:, 1:, None], 100.0)
    assert perplexity([nll_po_tokenu(z, IDS)]) == pytest.approx(1, rel=1e-12)


def test_isto_kao_cross_entropy():                        # nezavisna implementacija
    z = torch.randn(3, 20, V, generator=torch.Generator().manual_seed(1)) * 5
    ce = F.cross_entropy(z[:, :-1].reshape(-1, V).double(), IDS[:, 1:].reshape(-1))
    assert perplexity([nll_po_tokenu(z, IDS)]) == pytest.approx(math.exp(ce), rel=1e-12)


def test_nejednaki_delovi():                              # prosek proseka bi ovde dao exp(1.5)
    assert perplexity([torch.ones(90), torch.full((10,), 2.0)]) == pytest.approx(math.exp(1.1), rel=1e-12)


def test_nan_se_ne_sakriva():
    assert math.isnan(perplexity([torch.tensor([1.0, float("nan")])]))


@pytest.mark.parametrize("n,d,b", [(1000, 100, 10), (1005, 100, 3), (512, 512, 1), (300_000, 512, 40)])
def test_prozori(n, d, b):
    p = prozori(n, d, b)
    assert len(p) == b and p[0] == 0 and p[-1] + d <= n
    assert all(y - x >= d for x, y in zip(p, p[1:]))      # bez preklapanja


def test_previse_prozora():
    with pytest.raises(ValueError):
        prozori(1000, 100, 11)
