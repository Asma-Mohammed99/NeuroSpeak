from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd


SUBJECT_FIELDS = {
    "subject": str,
    "n_trials": int,
    "n_folds": int,
    "ensemble_accuracy": float,
    "ensemble_balanced_accuracy": float,
    "ensemble_macro_f1": float,
    "ensemble_weighted_f1": float,
    "ensemble_cohen_kappa": float,
    "single_lr_accuracy": float,
    "single_lr_balanced_accuracy": float,
    "single_lr_macro_f1": float,
    "single_lr_weighted_f1": float,
    "single_lr_cohen_kappa": float,
    "ensemble_gain_accuracy": float,
    "mean_vmd_channels_per_trial": float,
}


@dataclass(frozen=True)
class NotebookSummary:
    subject_results: pd.DataFrame
    aggregate_accuracy: float | None
    aggregate_macro_f1: float | None
    chance_accuracy: float
    protocol: str
    project: str


def _all_output_text(notebook: dict[str, Any]) -> list[str]:
    chunks: list[str] = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            text = output.get("text")
            if text:
                chunks.append("".join(text) if isinstance(text, list) else str(text))
            data = output.get("data", {})
            plain = data.get("text/plain")
            if plain:
                chunks.append("".join(plain) if isinstance(plain, list) else str(plain))
    return chunks


def _parse_subject_blocks(chunks: list[str]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for chunk in chunks:
        if "Subject result:" not in chunk:
            continue
        block = chunk.split("Subject result:", 1)[1]
        record: dict[str, Any] = {}
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            match = re.match(r"^([a-zA-Z][a-zA-Z0-9_]+)\s+(.+?)$", line)
            if not match:
                continue
            key, raw_value = match.groups()
            if key not in SUBJECT_FIELDS:
                continue
            caster = SUBJECT_FIELDS[key]
            value = raw_value.strip()
            try:
                if caster is str:
                    record[key] = value
                elif caster is int:
                    record[key] = int(float(value))
                else:
                    record[key] = float(value)
            except ValueError:
                continue
        if "subject" in record and "ensemble_accuracy" in record:
            records.append(record)

    if not records:
        return pd.DataFrame(columns=list(SUBJECT_FIELDS))

    frame = pd.DataFrame(records).drop_duplicates(subset=["subject"], keep="last")
    for column, caster in SUBJECT_FIELDS.items():
        if column not in frame.columns:
            frame[column] = pd.NA
        if caster is not str:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[list(SUBJECT_FIELDS)].sort_values("subject").reset_index(drop=True)


def _parse_summary_json(notebook: dict[str, Any]) -> dict[str, Any]:
    for cell in notebook.get("cells", []):
        source = "".join(cell.get("source", []))
        if '"aggregate_accuracy"' not in source or '"chance_accuracy"' not in source:
            continue
        for output in cell.get("outputs", []):
            text = output.get("text")
            if not text:
                continue
            rendered = "".join(text) if isinstance(text, list) else str(text)
            match = re.search(r"FINAL SUMMARY\s*(\{.*?\})", rendered, flags=re.S)
            if match:
                try:
                    return json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass
    return {}


def parse_notebook(notebook_bytes: bytes) -> NotebookSummary:
    try:
        notebook = json.loads(notebook_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("The uploaded file is not a readable Jupyter notebook.") from exc

    chunks = _all_output_text(notebook)
    subject_results = _parse_subject_blocks(chunks)
    summary = _parse_summary_json(notebook)

    if subject_results.empty:
        raise ValueError(
            "No completed per-subject results were found. Run the evaluation cells and save the notebook with outputs first."
        )

    aggregate_accuracy = summary.get("aggregate_accuracy")
    aggregate_macro_f1 = summary.get("aggregate_macro_f1")
    if aggregate_accuracy is None:
        aggregate_accuracy = float(subject_results["ensemble_accuracy"].mean())
    if aggregate_macro_f1 is None:
        aggregate_macro_f1 = float(subject_results["ensemble_macro_f1"].mean())

    return NotebookSummary(
        subject_results=subject_results,
        aggregate_accuracy=float(aggregate_accuracy),
        aggregate_macro_f1=float(aggregate_macro_f1),
        chance_accuracy=float(summary.get("chance_accuracy", 0.25)),
        protocol=str(summary.get("protocol", "Subject-specific cross-validation")),
        project="NeuroSpeak AI",
    )
