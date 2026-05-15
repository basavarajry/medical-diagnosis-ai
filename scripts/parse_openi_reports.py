#!/usr/bin/env python3
"""Build data/openi/reports.csv from extracted NLMCXR XML reports."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "openi" / "reports_raw"
OUT = PROJECT / "data" / "openi" / "reports.csv"


def _text(el) -> str:
    if el is None or el.text is None:
        return ""
    return re.sub(r"\s+", " ", el.text).strip()


def parse_xml(path: Path) -> dict | None:
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError:
        return None
    uid = path.stem
    abstract = root.find(".//AbstractText")
    findings, impression = "", ""
    if abstract is not None:
        for child in abstract:
            label = (child.get("Label") or "").lower()
            if "finding" in label:
                findings = _text(child)
            elif "impression" in label:
                impression = _text(child)
        if not findings and not impression:
            findings = _text(abstract)
    return {"uid": uid, "findings": findings, "impression": impression}


def main() -> None:
    rows = []
    for xml_path in RAW.rglob("*.xml"):
        rec = parse_xml(xml_path)
        if rec:
            rows.append(rec)
    if not rows:
        print(f"No XML found under {RAW}")
        return
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} reports to {OUT}")


if __name__ == "__main__":
    main()
