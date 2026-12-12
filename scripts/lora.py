"""
LoRA for the image encoder: each chosen linear layer W gets a small trainable update
B @ A (rank r), so the layer computes W x + scale * B A x. Only A and B are trained.
After training the update can be added into W, so no extra layer is needed at inference.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_TARGETS = ("attn.qkv", "attn.proj", "mlp.w3")


class LoRALinear(nn.Module):
    def __init__(self, base, rank=16, alpha=16.0):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))   # zero: starts as "no change"
        # Some encoder code reads these from the layer directly.
        self.in_features, self.out_features = base.in_features, base.out_features

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale
        return out + delta.to(out.dtype)


def _get(module, path):
    for part in path.split("."):
        module = getattr(module, part)
    return module


def _set(module, path, value):
    parts = path.split(".")
    for part in parts[:-1]:
        module = getattr(module, part)
    setattr(module, parts[-1], value)


def inject(vit, rank=16, alpha=16.0, targets=DEFAULT_TARGETS, first_block=0):
    """Wraps the chosen linear layers in every block from first_block on. Returns the wrappers."""
    wrapped = {}
    for i, block in enumerate(vit.blocks):
        if i < first_block:
            continue
        for t in targets:
            base = _get(block, t)
            lora = LoRALinear(base, rank, alpha).to(base.weight.device)
            _set(block, t, lora)
            wrapped[f"blocks.{i}.{t}"] = lora
    return wrapped


def lora_state(wrapped):
    return {name: {"A": m.A.detach().float().cpu(), "B": m.B.detach().float().cpu()} for name, m in wrapped.items()}


def save_lora(wrapped, path, rank, alpha, targets, first_block, **extra):
    torch.save({"rank": rank, "alpha": alpha, "targets": list(targets), "first_block": first_block,
                "state": lora_state(wrapped), **extra}, path)


def load_lora(vit, path):
    """Adds the saved LoRA layers to a ViT. They follow the dtype of the layer they wrap."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    wrapped = inject(vit, d["rank"], d["alpha"], tuple(d["targets"]), d["first_block"])
    with torch.no_grad():
        for name, m in wrapped.items():
            w = m.base.weight
            m.A.copy_(d["state"][name]["A"].to(w.device))
            m.B.copy_(d["state"][name]["B"].to(w.device))
            m.A.data = m.A.data.to(w.dtype)
            m.B.data = m.B.data.to(w.dtype)
    return wrapped, d


def merge(vit, wrapped):
    """Adds each update into the layer's own weight and removes the LoRA layers."""
    with torch.no_grad():
        for name, m in wrapped.items():
            w = m.base.weight
            update = m.scale * (m.B.float() @ m.A.float())
            w.copy_((w.float() + update).to(w.dtype))
            _set(vit, name, m.base)


def n_params(wrapped):
    return sum(m.A.numel() + m.B.numel() for m in wrapped.values())
