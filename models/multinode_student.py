"""Lightweight Multi-Node 1D-TCN + Cross-Node Attention Student with Rank-8 LoRA adapters."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Linear layer with optional rank-r LoRA adapter for ~15 KB per-room calibration."""

    def __init__(self, in_f: int, out_f: int, rank: int = 8) -> None:
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.lora_a = nn.Parameter(torch.zeros(in_f, rank))
        self.lora_b = nn.Parameter(torch.zeros(rank, out_f))
        nn.init.kaiming_uniform_(self.lora_a, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a) @ self.lora_b


class MultinodeStudentNet(nn.Module):
    """Per-node 1D-TCN -> Cross-Node Attention (with node_mask) -> Multi-Task Heads."""

    def __init__(
        self,
        num_subcarriers: int = 52,
        d_model: int = 96,
        num_activities: int = 6,
        num_zones: int = 9,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.node_tcn = nn.Sequential(
            nn.Conv1d(2 * num_subcarriers, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, dilation=2, padding=4),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.presence_head = LoRALinear(d_model, 1, rank=8)
        self.activity_head = LoRALinear(d_model, num_activities, rank=8)
        self.zone_head = LoRALinear(d_model, num_zones, rank=8)
        self.xy_head = LoRALinear(d_model, 2, rank=8)

    def forward(self, csi: torch.Tensor, node_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        # csi: [B, 3, 2, T, K], node_mask: [B, 3] (1=online, 0=dropped)
        b, m, c, t, k = csi.shape
        x = csi.permute(0, 1, 2, 4, 3).reshape(b * m, c * k, t)  # [B*3, 2*K, T]
        emb = self.node_tcn(x).squeeze(-1).reshape(b, m, self.d_model)  # [B, 3, D]

        key_pad = ~node_mask.bool()
        attn_out, _ = self.cross_attn(emb, emb, emb, key_padding_mask=key_pad)
        fused = self.norm(emb + attn_out)
        weights = node_mask.unsqueeze(-1).float()
        pooled = (fused * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)  # [B, D]

        return {
            "presence_logit": self.presence_head(pooled).squeeze(-1),
            "activity_logits": self.activity_head(pooled),
            "zone_logits": self.zone_head(pooled),
            "xy_m": self.xy_head(pooled),
        }
