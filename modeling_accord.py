"""Zero-Dollar-InifX-V1-Base inference for Transformers 4.57.6."""

import copy

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.glm4_moe.modeling_glm4_moe import (
    Glm4MoeForCausalLM as Glm4MoeLM,
    Glm4MoeMLP,
    Glm4MoeTopkRouter,
)


def _spread(i, count):
    return i * count // 45 != (i - 1) * count // 45


class AccordDense(Glm4MoeMLP):
    def __init__(self, config):
        super().__init__(config)
        self.extra_up = nn.Parameter(torch.zeros(5879, config.hidden_size))
        self.extra_down = nn.Parameter(torch.zeros(config.hidden_size, 5879))

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))
        main = gate * self.up_proj(x)
        extra = gate[..., :5879] * F.linear(x, self.extra_up)
        # The checkpoint already splits the first 5879 output columns in half.
        down = torch.cat((self.down_proj.weight, self.extra_down), dim=1)
        return F.linear(torch.cat((main, extra), dim=-1), down)


class AccordRouter(Glm4MoeTopkRouter):
    def __init__(self, config, layer_idx):
        super().__init__(config)
        if _spread(layer_idx, 7):
            self.extra_keys = nn.Parameter(torch.zeros(4, config.hidden_size))
            self.extra_bias = nn.Parameter(torch.zeros(4))

    def forward(self, hidden_states):
        # Duplicate rows and extra keys are stored, but only 128 distinct
        # experts compete for the agreement route.
        x = hidden_states.reshape(-1, self.config.hidden_size)
        raw = F.linear(x.float(), self.weight[:128].float()).sigmoid()
        scores = raw + self.e_score_correction_bias[:128]
        values, ids = scores.topk(self.top_k, dim=1)
        head, tail = ids[:, :8], ids[:, 8:]

        def normalized(indices):
            weights = raw.gather(1, indices)
            return weights / weights.sum(1, keepdim=True).clamp_min(1e-20)

        weights = normalized(head)
        gap = values[:, 7:8] - values[:, 8:9]
        base = (1 - gap / 0.004).clamp(0, 1)
        spacing = ((values[:, 3:4] - values[:, 7:8]) / 4).clamp_min(1e-6)
        relative = (1 - gap / spacing).clamp(0, 1)
        raw8 = raw.gather(1, head[:, 7:8])
        raw9 = raw.gather(1, tail[:, :1])
        support = (1 - (raw8 - raw9).clamp_min(0) / (0.10 * raw8).clamp_min(1e-12)).clamp(0, 1)
        closeness = base + support * relative * (relative - base).clamp_min(0)
        mass = weights[:, 7:8] * 0.25 * closeness

        # Near ties draw weight from rank eight. Otherwise split the leading
        # experts' weights equally between each original and a physical twin.
        twins = head[:, :tail.shape[1]]
        copies = torch.where(twins < self.n_routed_experts - 256, 256 + twins, 128 + twins)
        extra_ids = torch.where(mass > 0, 128 + tail, copies)
        split = torch.where(mass > 0, 0.0, weights[:, :tail.shape[1]] * 0.5)
        independent = weights.clone()
        independent[:, 7:8] -= mass
        independent[:, :tail.shape[1]] -= split
        extra = mass * normalized(tail) + split
        return torch.cat((head, extra_ids), 1), torch.cat((independent, extra), 1)


class Glm4MoeForCausalLM(Glm4MoeLM):
    _keep_in_fp32_modules_strict = ["gate"]

    def __init__(self, config):
        super().__init__(config)
        self.model.layers[0].mlp = AccordDense(config)
        for i, layer in enumerate(self.model.layers[1:], 1):
            cfg = copy.copy(config)
            cfg.n_routed_experts = 260 + 4 * _spread(i, 20)
            cfg.num_experts_per_tok = 11 + _spread(i, 10)
            layer.mlp.config = cfg
            del layer.mlp.experts[cfg.n_routed_experts:]
            layer.mlp.gate = AccordRouter(cfg, i)
        self.post_init()


Glm4MoeForCausalLM.register_for_auto_class("AutoModelForCausalLM")
