"""Few-shot per-room LoRA adapter calibration (~15 KB adapter checkpoint)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from models.multinode_student import MultinodeStudentNet


def calibrate_room_lora(
    model: MultinodeStudentNet,
    csi: torch.Tensor,
    node_mask: torch.Tensor,
    activity_id: torch.Tensor,
    out_adapter_path: str | Path,
    steps: int = 25,
    lr: float = 1e-3,
) -> Path:
    """Freeze backbone and adapt only rank-8 LoRA parameters on target-room windows."""
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" in name

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model(csi, node_mask)
        loss = F.cross_entropy(out["activity_logits"], activity_id)
        loss.backward()
        opt.step()

    lora_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k
    }
    path = Path(out_adapter_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state, path)
    return path
