"""Oblast 2: ceo SmolLM2 napisan rucno, BEZ biblioteke transformers, u FP64. Poredi se sa golden-om po slojevima.

Parametri se citaju iz originalnog config.json, a tezine direktno iz .safetensors fajla.
  python rucno.py                  prave tezine (CPU)
  python rucno.py --theta 10000    namerna greska: poredjenje MORA da padne
  python rucno.py --proba          nasumicne tezine, uz folder referenca_proba/
"""
import argparse, json, math, sys
import torch

REPO, REV = "HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
PRAG = 1e-5      # privremeno: ~10x greska same reference (8.2e-7); prava tolerancija dolazi u Oblasti 3


def rms_norm(x, g, eps):
    return g * x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)


def rope(x, theta):
    """x: (glave, S, d). Par (x[i], x[i+d/2]) je kompleksan broj; pozicija p ga zarotira za ugao p*w_i."""
    S, d = x.shape[-2:]
    w = torch.tensor([theta ** (-2 * i / d) for i in range(d // 2)], dtype=torch.float64)
    z = torch.complex(x[..., :d // 2], x[..., d // 2:])
    z = z * torch.polar(torch.ones(S, d // 2, dtype=torch.float64), torch.arange(S, dtype=torch.float64)[:, None] * w)
    return torch.cat([z.real, z.imag], -1)


def attention(x, t, c):
    S, D = x.shape
    H, G = c["num_attention_heads"], c["num_key_value_heads"]
    d = D // H
    q = (x @ t["self_attn.q_proj.weight"].T).view(S, H, d).transpose(0, 1)       # (9, S, 64)
    k = (x @ t["self_attn.k_proj.weight"].T).view(S, G, d).transpose(0, 1)       # (3, S, 64)
    v = (x @ t["self_attn.v_proj.weight"].T).view(S, G, d).transpose(0, 1)       # (3, S, 64)
    q, k = rope(q, c["rope_theta"]), rope(k, c["rope_theta"])
    izlaz = []
    for h in range(H):
        g = h // (H // G)                                                        # 3 susedne q glave dele jednu k/v glavu
        s = q[h] @ k[g].T / math.sqrt(d)                                         # (S, S)
        s = s.masked_fill(torch.ones(S, S, dtype=torch.bool).triu(1), -math.inf) # buducnost je zabranjena
        s = s - s.max(-1, keepdim=True).values                                   # stabilan softmax, Nedelja 4
        e = s.exp()
        izlaz.append(e / e.sum(-1, keepdim=True) @ v[g])
    return torch.cat(izlaz, -1) @ t["self_attn.o_proj.weight"].T


def mlp(x, t):
    a = x @ t["mlp.gate_proj.weight"].T
    return (a * torch.sigmoid(a) * (x @ t["mlp.up_proj.weight"].T)) @ t["mlp.down_proj.weight"].T


def sloj(x, t, c):
    x = x + attention(rms_norm(x, t["input_layernorm.weight"], c["rms_norm_eps"]), t, c)
    return x + mlp(rms_norm(x, t["post_attention_layernorm.weight"], c["rms_norm_eps"]), t)


def ucitaj(proba):
    if proba:
        from referenca import ucitaj as u
        m = u(True)[0]
        c = {k: getattr(m.config, k) for k in ("num_attention_heads", "num_key_value_heads", "num_hidden_layers", "rms_norm_eps")}
        return {k: v.detach().double() for k, v in m.state_dict().items()}, {**c, "rope_theta": 100000.0}, "referenca_proba"
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    c = json.load(open(hf_hub_download(REPO, "config.json", revision=REV)))
    return {k: v.double() for k, v in load_file(hf_hub_download(REPO, "model.safetensors", revision=REV)).items()}, c, "referenca"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proba", action="store_true")
    p.add_argument("--theta", type=float)
    a = p.parse_args()
    T, c, folder = ucitaj(a.proba)
    if a.theta:
        c["rope_theta"] = a.theta
    ids = torch.load(f"{folder}/ulazi.pt", weights_only=True)["golden"][0]
    G = torch.load(f"{folder}/golden.pt", weights_only=True)
    rel = lambda x, y: ((x - y.double()).norm() / y.double().norm()).item()

    x = T["model.embed_tokens.weight"][ids]
    greske = [rel(x, G["slojevi"][0][0])]
    for i in range(c["num_hidden_layers"]):
        pre = f"model.layers.{i}."
        x = sloj(x, {k[len(pre):]: v for k, v in T.items() if k.startswith(pre)}, c)
        greske.append(rel(x, G["slojevi"][i + 1][0]))
    z = rms_norm(x, T["model.norm.weight"], c["rms_norm_eps"]) @ T["model.embed_tokens.weight"].T
    n = G["logiti"].shape[1]
    e_z = rel(z[-n:], G["logiti"][0])
    print(f"rope_theta {c['rope_theta']:.0f} | rucno (FP64) ↔ golden (FP32), relativna razlika:")
    print(f"  embedding {greske[0]:.1e} | sloj 1 {greske[1]:.1e} | najveca {max(greske):.1e} (posle sloja {greske.index(max(greske))})"
          f" | poslednji {greske[-1]:.1e} | logiti {e_z:.1e}")
    dobro = max(greske + [e_z]) < PRAG
    print("SLAZE SE" if dobro else f"NE SLAZE SE: prvi sloj preko praga {PRAG:g} je {next((i for i, g in enumerate(greske) if g >= PRAG), 'logiti')}")
    sys.exit(not dobro)


if __name__ == "__main__":
    main()
