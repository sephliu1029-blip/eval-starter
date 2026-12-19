from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%m-%d-%Y", "%B %d %Y")


def clean_text(value: Any, title_case: bool = False) -> str:
    text = "" if value is None else str(value)
    collapsed = re.sub(r"\s+", " ", text.strip())
    return collapsed.title() if title_case else collapsed


def parse_iso_date(raw_date: Any) -> str | None:
    text = clean_text(raw_date)
    if not text:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def load_records(input_path: Path) -> list[dict[str, Any]]:
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        with input_path.open("r", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if suffix == ".json":
        data = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {input_path}")
        return data
    raise ValueError(f"Unsupported input format: {suffix}")


def score_confidence(name: str, location: str, notes: str) -> tuple[float, list[str]]:
    """Deterministic stand-in for an LLM/classifier confidence & anomaly check."""
    score = 0.96
    flags: list[str] = []

    if re.search(r"[?]|[^A-Za-z0-9\s\-.,']", name):
        score -= 0.45
        flags.append("ocr_noise_in_name")
    if not location:
        score -= 0.25
        flags.append("missing_location")
    if len(notes) < 4:
        score -= 0.10
        flags.append("sparse_notes")

    return round(max(score, 0.0), 2), flags


def run_pipeline(input_paths: list[Path], output_dir: Path, logs_dir: Path) -> dict[str, Any]:
    threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    cleaned_rows: list[dict[str, Any]] = []
    flagged_rows: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    total_rows = 0

    def record_flag(source_file: str, raw_row: dict[str, Any], reason: str, confidence: float | None = None) -> None:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        flagged_rows.append({
            "source_file": source_file,
            "reason": reason,
            "confidence": confidence,
            "raw": raw_row,
        })

    for path in input_paths:
        rows = load_records(path)
        for row in rows:
            total_rows += 1
            record_id = clean_text(row.get("record_id"))
            name = clean_text(row.get("name"), title_case=True)
            location = clean_text(row.get("location"), title_case=True)
            notes = clean_text(row.get("notes"))
            iso_date = parse_iso_date(row.get("event_date"))

            # Stage 2: Schema / identity validation (fail fast before expensive passes)
            if not record_id or not name:
                record_flag(path.name, row, "missing_required_field")
                continue
            if record_id in seen_ids:
                record_flag(path.name, row, "duplicate_record_id")
                continue

            # Stage 3: Deterministic normalization check
            if iso_date is None:
                record_flag(path.name, row, "unparseable_date")
                continue

            # Stage 4 & 5: Classifier/LLM confidence gate (stubbed for offline determinism)
            confidence, signals = score_confidence(name, location, notes)
            if confidence < threshold:
                record_flag(
                    path.name,
                    row,
                    f"low_confidence:{','.join(signals) or 'threshold'}",
                    confidence=confidence,
                )
                continue

            # Stage 6 (accepted path): Commit normalized record + deduplication key
            seen_ids.add(record_id)
            cleaned_rows.append({
                "record_id": record_id,
                "name": name,
                "event_date": iso_date,
                "location": location or "UNKNOWN",
                "notes": notes,
                "confidence": confidence,
                "source_file": path.name,
            })

    summary = {
        "total_rows": total_rows,
        "cleaned_count": len(cleaned_rows),
        "flagged_count": len(flagged_rows),
        "confidence_threshold": threshold,
        "pass_rate": round(len(cleaned_rows) / total_rows, 3) if total_rows else 0.0,
        "reasons": reason_counts,
    }

    (output_dir / "cleaned.json").write_text(json.dumps(cleaned_rows, indent=2), encoding="utf-8")
    (logs_dir / "flagged_rows.json").write_text(json.dumps(flagged_rows, indent=2), encoding="utf-8")
    (logs_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_pipeline(
        input_paths=[Path("data/sample_raw.csv"), Path("data/sample_raw.json")],
        output_dir=Path("data"),
        logs_dir=Path("logs"),
    )
    print(json.dumps(result, indent=2))