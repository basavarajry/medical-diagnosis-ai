"""Inference for radiology report generation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image

from configs.report_config import ReportConfig, get_report_config
from models.report_generator import RadiologyReportGenerator, load_report_checkpoint
from preprocessing.text_tokenizer import ReportTokenizer, clean_medical_text

logger = logging.getLogger(__name__)


@dataclass
class ReportResult:
    findings: str
    impression: str
    report_text: str

    def to_dict(self) -> dict:
        return {
            "findings": self.findings,
            "impression": self.impression,
            "report_text": self.report_text,
        }


def _is_low_quality_report(text: str) -> bool:
    """Detect untrained GPT-2 gibberish vs real radiology text."""
    if len(text) < 20:
        return True
    lowered = text.lower()
    junk_markers = ("new york times", "more-familiar", "the first of the new")
    if any(m in lowered for m in junk_markers):
        return True
    medical_terms = ("opacity", "pneumonia", "effusion", "cardio", "lung", "pleural", "normal", "acute")
    if not any(t in lowered for t in medical_terms) and len(text) > 80:
        return True
    return False


def report_from_classification(
    predicted_labels: list[str],
    probabilities: dict[str, float],
) -> ReportResult:
    """Template report driven by chest X-ray classifier (demo until Open-I model is trained)."""
    if predicted_labels:
        top = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:5]
        prob_text = ", ".join(f"{k} ({v:.0%})" for k, v in top if v >= 0.5)
        findings = (
            f"Automated analysis suggests possible findings: {', '.join(predicted_labels)}. "
            f"Model scores: {prob_text}."
        )
        impression = (
            f"Correlate clinically. Consider {predicted_labels[0]} in the differential "
            "pending physician review. Not a definitive diagnosis."
        )
    else:
        findings = (
            "No disease label exceeded the decision threshold on automated multi-label screening. "
            "Does not exclude subtle findings."
        )
        impression = "Recommend clinical correlation. Automated screening only — not for standalone diagnosis."

    full = f"findings: {findings} impression: {impression}"
    return ReportResult(findings=findings, impression=impression, report_text=full)


def _parse_findings_impression(text: str) -> tuple[str, str]:
    text = clean_medical_text(text)
    findings_m = re.search(r"findings:\s*(.*?)(?=impression:|$)", text)
    impression_m = re.search(r"impression:\s*(.*)$", text)
    findings = findings_m.group(1).strip() if findings_m else text
    impression = impression_m.group(1).strip() if impression_m else ""
    return findings, impression


class ReportInference:
    def __init__(self, config: Optional[ReportConfig] = None) -> None:
        from transformers import ViTImageProcessor

        self.config = config or get_report_config()
        self.device = self.config.device
        self.has_trained_checkpoint = self.config.checkpoint_path.is_file()
        if self.has_trained_checkpoint:
            self.model, _ = load_report_checkpoint(self.config.checkpoint_path, device=self.device)
        else:
            logger.warning("Report checkpoint missing; using pretrained ViT+GPT-2")
            self.model = RadiologyReportGenerator().to(self.device)
        tok_dir = self.config.tokenizer_dir
        self.tokenizer = ReportTokenizer.load(tok_dir) if tok_dir.is_dir() else ReportTokenizer()
        self.processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

    @torch.inference_mode()
    def generate(
        self,
        image: Union[str, Path, Image.Image],
        *,
        predicted_labels: Optional[list[str]] = None,
        probabilities: Optional[dict[str, float]] = None,
    ) -> ReportResult:
        if not self.has_trained_checkpoint and predicted_labels is not None:
            return report_from_classification(
                predicted_labels,
                probabilities or {},
            )

        if isinstance(image, (str, Path)):
            pil = Image.open(image).convert("RGB")
        else:
            pil = image.convert("RGB")
        pixels = self.processor(images=pil, return_tensors="pt")["pixel_values"].to(self.device)
        raw = self.model.generate_report(pixels, self.tokenizer)

        if _is_low_quality_report(raw) and predicted_labels is not None:
            logger.info("Using classification-based report fallback (ViT+GPT-2 not fine-tuned)")
            return report_from_classification(predicted_labels, probabilities or {})

        findings, impression = _parse_findings_impression(raw)
        return ReportResult(
            findings=findings or "no acute findings",
            impression=impression or "unremarkable study",
            report_text=raw,
        )
