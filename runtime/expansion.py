import copy

import torch
import torch.nn.functional as F
from sglang.srt.layers.moe.topk import StandardTopKOutput


def spread(i, n):
    return i * n // 45 != (i - 1) * n // 45


def slots(i):
    return 260 + 4 * spread(i, 20)


def calls(i):
    return 11 + spread(i, 10)


def install(ns):
    Sparse = ns["Glm4MoeSparseMoeBlock"]
    Dense = ns["Glm4MoeMLP"]
    init_sparse, init_dense = Sparse.__init__, Dense.__init__
    dense_forward = Dense.forward

    def sparse_init(self, config, layer_id, **kwargs):
        config = copy.copy(config)
        config.n_routed_experts = slots(layer_id)
        config.num_experts_per_tok = calls(layer_id)
        init_sparse(self, config, layer_id, **kwargs)
        self.experts.uses_expert_location = False
        if spread(layer_id, 7):
            self.gate.extra_keys = torch.nn.Parameter(
                torch.empty_like(self.gate.weight[:4]), requires_grad=False
            )
            self.gate.extra_bias = torch.nn.Parameter(
                torch.empty_like(self.gate.e_score_correction_bias[:4]), requires_grad=False
            )

    def dense_init(self, *args, **kwargs):
        init_dense(self, *args, **kwargs)
        if not kwargs.get("prefix", "").endswith("layers.0.mlp"):
            return
        assert not self.down_proj.reduce_results
        weight = self.down_proj.weight
        hidden, width = weight.shape
        start = min(5879, width * torch.distributed.get_rank())
        end = min(5879, start + width)
        n = end - start

        # Both checkpoint slices load directly into the original single-GEMM layout.
        if n:
            self.register_buffer(
                "merged_down", weight.new_empty(hidden, width + n), persistent=False
            )
            weight.data = self.merged_down[:, :width]
            down = self.merged_down[:, width:]
        else:
            down = weight.new_empty(hidden, 0)
        self.extra_up = torch.nn.Parameter(weight.new_empty(n, hidden), requires_grad=False)
        self.extra_down = torch.nn.Parameter(down, requires_grad=False)
        self.extra_up.weight_loader = lambda p, w: p.data.copy_(w[start:end])
        self.extra_down.weight_loader = lambda p, w: p.data.copy_(w[:, start:end])

    def dense(self, x, forward_batch=None):
        if not hasattr(self, "extra_up") or not len(self.extra_up):
            return dense_forward(self, x, forward_batch)
        gate_up = self.gate_up_proj(x)[0]
        gate = gate_up.chunk(2, dim=-1)[0]
        a = self.act_fn(gate_up)
        extra = F.silu(gate[:, :len(self.extra_up)]) * F.linear(x, self.extra_up)
        return F.linear(torch.cat((a, extra), dim=-1), self.merged_down)

    def sparse(self, x, forward_batch=None):
        logits = F.linear(x.float(), self.gate.weight[:128])
        raw = logits.sigmoid()
        corrected = raw + self.gate.e_score_correction_bias[:128]
        values, ids = corrected.topk(self.top_k, dim=1)
        head, tail = ids[:, :8], ids[:, 8:]

        def norm(indices):
            scores = raw.gather(1, indices)
            return scores / scores.sum(1, keepdim=True).clamp_min(1e-20)

        w, tw = norm(head), norm(tail)
        share = self._forward_shared_experts(x)
        gap = values[:, 7:8] - values[:, 8:9]
        base = (1 - gap / .004).clamp(0, 1)
        spacing = ((values[:, 3:4] - values[:, 7:8]) / 4).clamp_min(1e-6)
        relative = (1 - gap / spacing).clamp(0, 1)
        raw8 = raw.gather(1, head[:, 7:8])
        raw9 = raw.gather(1, tail[:, :1])
        support = (1 - (raw8 - raw9).clamp_min(0) / (.10 * raw8).clamp_min(1e-12)).clamp(0, 1)
        closeness = base + support * relative * (relative - base).clamp_min(0)
        mass = w[:, 7:8] * .25 * closeness

        # With no transfer, split the leading contributions across identical slots.
        n = tail.shape[1]
        twins = head[:, :n]
        replicas = torch.where(twins < slots(self.layer_id) - 256, 256 + twins, 128 + twins)
        extra_ids = torch.where(mass > 0, 128 + tail, replicas)
        split = torch.where(mass > 0, 0., w[:, :n] * .5)
        independent = w.clone()
        independent[:, 7:8] -= mass
        independent[:, :n] -= split
        routes = StandardTopKOutput(
            torch.cat((independent, mass * tw + split), 1).contiguous(),
            torch.cat((head, extra_ids), 1).int().contiguous(),
            logits,
        )
        return self.experts(x, routes) + share

    Sparse.__init__, Sparse.forward = sparse_init, sparse
    Dense.__init__, Dense.forward = dense_init, dense
