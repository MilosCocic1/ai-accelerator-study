"""Oblast 3: mere razlike dva tenzora oblika (S, D). Racuna se u FP64."""
import torch


def mere(a, r):
    a, r = a.double().cpu().reshape(-1, r.shape[-1]), r.double().cpu().reshape(-1, r.shape[-1])
    d = a - r
    x, y = a.flatten(), r.flatten()
    xc, yc = x - x.mean(), y - y.mean()
    return dict(max_abs=d.abs().max().item(),
                rel=(d.norm() / r.norm()).item(),
                rel_token=(d.norm(dim=1) / r.norm(dim=1)).max().item(),          # najgori token
                kanal_med=(d.norm(dim=0) / r.norm(dim=0)).median().item(),       # tipican kanal
                kanal_max=(d.norm(dim=0) / r.norm(dim=0)).max().item(),          # najgori kanal
                cos=(x @ y / (x.norm() * y.norm())).item(),
                pcc=(xc @ yc / (xc.norm() * yc.norm())).item())
