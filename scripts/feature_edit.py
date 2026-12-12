"""
Small edits applied to the image encoder's output before the decoder sees it.

  LinearEdit  one matrix and bias applied to every image token (fitted in closed form)
  ConvEdit    a small residual network that also looks at neighbouring tokens (trained)
"""

import torch
from torch import nn


class LinearEdit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):  # x: (B, C, H, W)
        return torch.einsum("bchw,cd->bdhw", x, self.weight) + self.bias[None, :, None, None]


class ConvEdit(nn.Module):
    def __init__(self, channels, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )
        nn.init.zeros_(self.net[-1].weight)   # starts as "change nothing"
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


def build(kind, channels, **kw):
    if kind == "linear":
        return LinearEdit(channels)
    if kind == "conv":
        return ConvEdit(channels, **kw)
    raise ValueError(kind)


def save_edit(module, path, kind, channels, **extra):
    torch.save({"kind": kind, "channels": channels, "state": module.state_dict(), **extra}, path)


def load_edit(path, device="cuda"):
    d = torch.load(path, map_location="cpu", weights_only=False)
    module = build(d["kind"], d["channels"], **d.get("build_kwargs", {}))
    module.load_state_dict(d["state"])
    return module.to(device).float().eval()
