"""Metrika zadatka: NLL po tokenu i perplexity. Bez modela, da moze da se testira sama."""
import math
import torch


def nll_po_tokenu(logits, ids):
    """logits (B, S, V), ids (B, S) -> (B, S-1), FP64. Logit na mestu i predvidja token i+1."""
    lp = torch.log_softmax(logits[:, :-1].double(), dim=-1)
    return -lp.gather(-1, ids[:, 1:, None])[..., 0]


def perplexity(delovi):
    """delovi: lista tenzora NLL-a. Stanje je (suma, broj), deli se JEDNOM, na kraju."""
    s = sum(d.double().sum().item() for d in delovi)
    n = sum(d.numel() for d in delovi)
    return math.exp(s / n)


def prozori(n_tokena, duzina, broj):
    """Poceci 'broj' prozora bez preklapanja, ravnomerno kroz ceo tekst (ne samo prvi clanci)."""
    ukupno = n_tokena // duzina
    if broj > ukupno:
        raise ValueError(f"trazeno {broj} prozora, ima ih {ukupno}")
    return [(i * ukupno // broj) * duzina for i in range(broj)]
