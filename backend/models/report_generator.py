"""
Vision Transformer encoder + GPT-2 decoder for radiology report generation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class RadiologyReportGenerator(nn.Module):
    """
    ViT image encoder projects to GPT-2 decoder cross-attention via
    learned projection (simplified encoder-decoder for reports).
    """

    def __init__(
        self,
        vit_name: str = "google/vit-base-patch16-224",
        gpt2_name: str = "gpt2",
        max_length: int = 128,
        freeze_vit: bool = False,
    ) -> None:
        from transformers import GPT2LMHeadModel, ViTModel

        super().__init__()
        self.max_length = max_length
        self.vit = ViTModel.from_pretrained(vit_name)
        self.decoder = GPT2LMHeadModel.from_pretrained(gpt2_name)
        hidden = self.decoder.config.n_embd
        vit_dim = self.vit.config.hidden_size
        self.image_proj = nn.Linear(vit_dim, hidden)

        if freeze_vit:
            for p in self.vit.parameters():
                p.requires_grad = False

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return projected image embedding ``(B, hidden)``."""
        outputs = self.vit(pixel_values=pixel_values)
        cls_embed = outputs.last_hidden_state[:, 0, :]
        return self.image_proj(cls_embed)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Any:
        img_embed = self.encode_image(pixel_values).unsqueeze(1)
        inputs_embeds = self.decoder.transformer.wte(input_ids)
        inputs_embeds = torch.cat([img_embed, inputs_embeds], dim=1)

        if attention_mask is not None:
            img_mask = torch.ones((attention_mask.size(0), 1), device=attention_mask.device, dtype=attention_mask.dtype)
            attention_mask = torch.cat([img_mask, attention_mask], dim=1)

        if labels is not None:
            ignore = torch.full((labels.size(0), 1), -100, device=labels.device, dtype=labels.dtype)
            labels = torch.cat([ignore, labels], dim=1)

        return self.decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

    @torch.inference_mode()
    def generate_report(
        self,
        pixel_values: torch.Tensor,
        tokenizer: Any,
        max_new_tokens: int = 64,
    ) -> str:
        """Greedy decode a report from an image batch of size 1."""
        self.eval()
        img_embed = self.encode_image(pixel_values).unsqueeze(1)
        input_ids = torch.tensor([[tokenizer.tokenizer.bos_token_id or tokenizer.tokenizer.eos_token_id]], device=pixel_values.device)
        inputs_embeds = torch.cat([img_embed, self.decoder.transformer.wte(input_ids)], dim=1)

        output_ids = self.decoder.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.tokenizer.pad_token_id,
        )
        text = tokenizer.decode(output_ids[0])
        return text


def save_report_checkpoint(
    path: Path | str,
    model: RadiologyReportGenerator,
    *,
    epoch: int = 0,
    metrics: Optional[dict[str, float]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "metrics": metrics or {}}, path)


def load_report_checkpoint(
    path: Path | str,
    model: Optional[RadiologyReportGenerator] = None,
    device: Optional[torch.device | str] = None,
) -> tuple[RadiologyReportGenerator, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Report checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
    if model is None:
        model = RadiologyReportGenerator()
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if device:
        model = model.to(device)
    model.eval()
    return model, ckpt
