"""Minimal LoRA linear layer for zeroth-order fine-tuning.

Unlike loralib, this implementation never merges the low-rank factors into the
base weight. ZO training perturbs lora_A / lora_B in place between forward
passes that run under model.eval(); a merge-on-eval layer would silently keep
using a stale merged weight.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Linear(nn.Linear):
    """nn.Linear with additive low-rank adapter: y = x W^T + b + (x A^T B^T) * scaling.

    lora_A has shape (r, in_features), lora_B has shape (out_features, r), so the
    effective weight is W + scaling * (lora_B @ lora_A) with scaling = lora_alpha / r.
    """

    def __init__(self, in_features, out_features, r, lora_alpha=1, lora_dropout=0.0, **kwargs):
        super().__init__(in_features, out_features, **kwargs)
        assert r > 0, "LoRA rank must be positive"
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
        self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
        self.reset_lora_parameters()
        # The base weight is frozen; only the adapter is trained.
        self.weight.requires_grad = False

    def reset_lora_parameters(self):
        # Standard LoRA init: A random, B zero, so the adapter starts as a no-op.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def rozo_init_(self, std=0.02):
        # RoZO init (EACL 2026, Sec. 6.2): both factors ~ N(0, std). With B = 0 the
        # tangent space {B dA + dB A} is degenerate and ZO gets no first-order signal,
        # so RoZO needs both factors nonzero at the starting point.
        with torch.no_grad():
            self.lora_A.normal_(mean=0.0, std=std)
            self.lora_B.normal_(mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.weight, bias=self.bias)
        result = result + (self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return result
