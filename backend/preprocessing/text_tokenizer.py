"""
Open-I style radiology report text preprocessing and tokenization.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterable, List, Optional

logger = logging.getLogger(__name__)

_MEDICAL_NOISE = re.compile(
    r"\b(compare|comparison|prior|unchanged|stable)\b",
    flags=re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")


def clean_medical_text(text: str) -> str:
    """
    Normalize radiology report text.

    - Lowercase
    - Collapse whitespace
    - Remove common non-diagnostic phrases
    """
    if not text or not str(text).strip():
        return ""
    t = str(text).lower().strip()
    t = _MEDICAL_NOISE.sub("", t)
    t = _WHITESPACE.sub(" ", t)
    return t.strip()


def load_openi_reports(csv_or_json_path: Path) -> List[dict]:
    """
    Load reports from CSV (columns: uid, findings, impression) or JSON list.

    Returns:
        List of dicts with ``uid``, ``findings``, ``impression``, ``full_text``.
    """
    path = Path(csv_or_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Report file not found: {path}")

    records: List[dict] = []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data:
            findings = clean_medical_text(item.get("findings", ""))
            impression = clean_medical_text(item.get("impression", ""))
            records.append(
                {
                    "uid": item.get("uid", ""),
                    "findings": findings,
                    "impression": impression,
                    "full_text": f"findings: {findings} impression: {impression}".strip(),
                }
            )
    else:
        import pandas as pd

        df = pd.read_csv(path)
        for _, row in df.iterrows():
            findings = clean_medical_text(str(row.get("findings", row.get("Findings", ""))))
            impression = clean_medical_text(str(row.get("impression", row.get("Impression", ""))))
            records.append(
                {
                    "uid": str(row.get("uid", row.get("UID", ""))),
                    "findings": findings,
                    "impression": impression,
                    "full_text": f"findings: {findings} impression: {impression}".strip(),
                }
            )
    logger.info("Loaded %d reports from %s", len(records), path)
    return records


class ReportTokenizer:
    """HuggingFace GPT-2 tokenizer wrapper with on-disk persistence."""

    def __init__(self, model_name: str = "gpt2", max_length: int = 128) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length

    def encode(self, text: str) -> dict:
        return self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=True)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(directory)
        (directory / "max_length.json").write_text(json.dumps({"max_length": self.max_length}))
        logger.info("Tokenizer saved to %s", directory)

    @classmethod
    def load(cls, directory: Path) -> "ReportTokenizer":
        from transformers import AutoTokenizer

        directory = Path(directory)
        tok = cls.__new__(cls)
        tok.tokenizer = AutoTokenizer.from_pretrained(directory)
        meta = directory / "max_length.json"
        tok.max_length = json.loads(meta.read_text()).get("max_length", 128) if meta.is_file() else 128
        return tok


def build_vocabulary(reports: List[str], save_dir: Path) -> ReportTokenizer:
    """Fit tokenizer on corpus and persist."""
    tokenizer = ReportTokenizer()
    for text in reports:
        tokenizer.encode(clean_medical_text(text))
    tokenizer.save(save_dir)
    return tokenizer
