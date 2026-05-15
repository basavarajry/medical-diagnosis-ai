"""
Train ViT + GPT-2 radiology report generator with BLEU validation.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import ViTImageProcessor

from configs.report_config import ReportConfig, get_report_config
from models.report_generator import RadiologyReportGenerator, save_report_checkpoint
from preprocessing.text_tokenizer import ReportTokenizer, clean_medical_text, load_openi_reports
from utils.bleu_evaluator import corpus_bleu_scores

logger = logging.getLogger(__name__)


class ReportDataset(Dataset):
    """Image-report pairs for training (synthetic fallback when no data)."""

    def __init__(self, records: list[dict], image_processor: ViTImageProcessor, tokenizer: ReportTokenizer) -> None:
        self.records = records
        self.image_processor = image_processor
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        import numpy as np
        from PIL import Image

        rec = self.records[index]
        # Synthetic random image when no file path
        if rec.get("image_path") and Path(rec["image_path"]).is_file():
            image = Image.open(rec["image_path"]).convert("RGB")
        else:
            image = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8))

        pixels = self.image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        encoded = self.tokenizer.encode(rec["full_text"])
        return {
            "pixel_values": pixels,
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }


def collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
    }


def train(config: Optional[ReportConfig] = None) -> Path:
    config = config or get_report_config()
    config.log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(config.log_dir / "train_report.log")],
        force=True,
    )

    if config.reports_path.is_file():
        records = load_openi_reports(config.reports_path)
    else:
        logger.warning("No Open-I reports at %s; using synthetic text samples", config.reports_path)
        records = [
            {"uid": str(i), "findings": "opacity in right lower lobe", "impression": "pneumonia", "full_text": "findings: opacity impression: pneumonia"}
            for i in range(50)
        ]

    tokenizer = ReportTokenizer(max_length=config.max_length)
    tokenizer.save(config.tokenizer_dir)
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    dataset = ReportDataset(records, processor, tokenizer)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate)

    model = RadiologyReportGenerator(max_length=config.max_length).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    best_bleu = -1.0
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in tqdm(loader, desc=f"Epoch {epoch}"):
            batch = {k: v.to(config.device) for k, v in batch.items()}
            outputs = model(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["input_ids"],
            )
            loss = outputs.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        # Validation BLEU on a small sample (teacher forcing references)
        model.eval()
        refs, hyps = [], []
        with torch.no_grad():
            for i in range(min(5, len(records))):
                rec = records[i]
                refs.append(rec["full_text"])
                item = dataset[i]
                pv = item["pixel_values"].unsqueeze(0).to(config.device)
                hyp = model.generate_report(pv, tokenizer, max_new_tokens=40)
                hyps.append(clean_medical_text(hyp))

        bleu = corpus_bleu_scores(refs, hyps)
        logger.info("Epoch %d | loss=%.4f | BLEU-4=%.4f", epoch, epoch_loss / max(len(loader), 1), bleu["bleu_4"])

        if bleu["bleu_4"] > best_bleu:
            best_bleu = bleu["bleu_4"]
            save_report_checkpoint(config.checkpoint_path, model, epoch=epoch, metrics=bleu)

    return config.checkpoint_path


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    train()
