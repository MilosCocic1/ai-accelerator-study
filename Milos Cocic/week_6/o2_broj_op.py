"""Oblast 2: koliko operatora host salje po prolazu? CPU, 30 slojeva, NASUMICNE tezine (broj ne zavisi od vrednosti tezina)."""
import collections, torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import LlamaConfig, LlamaForCausalLM

POGLED = {"view", "t", "_unsafe_view", "transpose", "slice", "select", "unsqueeze", "expand", "reshape", "alias", "detach"}


class Broj(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.c = collections.Counter()
    def __torch_dispatch__(self, f, t, a=(), k=None):
        n = f._overloadpacket.__name__
        if n not in POGLED:
            self.c[n] += 1
        return f(*a, **(k or {}))


m = LlamaForCausalLM(LlamaConfig(vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=30, num_attention_heads=9,
                                 num_key_value_heads=3, tie_word_embeddings=True, rope_theta=1e5)).eval()
ids, r = torch.randint(0, 49152, (1, 256)), {}
with torch.no_grad():
    for d, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        f = m.model.rotary_emb.inv_freq.clone(); m = m.to(dt); m.model.rotary_emb.inv_freq = f
        with Broj() as a: m(input_ids=ids, use_cache=False)
        with Broj() as b: o = m(input_ids=ids, use_cache=True, logits_to_keep=1)
        with Broj() as c: m(input_ids=ids[:, :1], cache=o.cache, use_cache=True)
        r[d] = c.c
        print(f"{d}: baseline iz Nedelje 5 {sum(a.c.values())} (ceka vrednost sa GPU-a: {a.c['_local_scalar_dense']}) | "
              f"prefill sa kesom {sum(b.c.values())} ({b.c['_local_scalar_dense']}) | decode {sum(c.c.values())} ({c.c['_local_scalar_dense']})")
print("decode, FP16 - FP32:", dict(r["fp16"] - r["fp32"]))
