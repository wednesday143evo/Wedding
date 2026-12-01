from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PairScore:
    similarity: float
    same_identity: bool


def metrics_at_threshold(pairs: list[PairScore], threshold: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for pair in pairs:
        predicted_same = pair.similarity >= threshold
        if predicted_same and pair.same_identity:
            tp += 1
        elif predicted_same:
            fp += 1
        elif pair.same_identity:
            fn += 1
        else:
            tn += 1

    total = tp + fp + tn + fn
    positive = tp + fn
    negative = tn + fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positive if positive else 0.0
    specificity = tn / negative if negative else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "threshold": threshold,
        "pair_count": total,
        "positive_pairs": positive,
        "negative_pairs": negative,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "false_accept_rate": fp / negative if negative else 0.0,
        "false_reject_rate": fn / positive if positive else 0.0,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def evaluate_pairs(pairs: list[PairScore], configured_threshold: float) -> dict[str, Any]:
    if not pairs:
        raise ValueError("The validation CSV must contain at least one labelled pair.")
    if not any(pair.same_identity for pair in pairs) or not any(
        not pair.same_identity for pair in pairs
    ):
        raise ValueError("Validation data must contain both same and different identity pairs.")
    thresholds = sorted({pair.similarity for pair in pairs} | {configured_threshold})
    measurements = [metrics_at_threshold(pairs, threshold) for threshold in thresholds]
    best = max(
        measurements,
        key=lambda result: (
            result["balanced_accuracy"],
            result["specificity"],
            result["threshold"],
        ),
    )
    configured = metrics_at_threshold(pairs, configured_threshold)
    return {
        "pair_count": len(pairs),
        "configured_threshold": configured,
        "best_validation_threshold": best,
        "threshold_sweep": measurements,
        "warning": (
            "Metrics describe this labelled validation set only; they do not guarantee "
            "performance on a different wedding, camera, group size, or population."
        ),
    }


def load_labelled_pairs(
    csv_path: Path,
    embed_image: Any,
    cosine_similarity: Any,
) -> tuple[list[PairScore], str]:
    required = {"image_a", "image_b", "same"}
    pairs: list[PairScore] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV columns must include image_a,image_b,same.")
        for line_number, row in enumerate(reader, start=2):
            same_value = (row["same"] or "").strip().lower()
            if same_value not in {"0", "1", "false", "true"}:
                raise ValueError(f"CSV line {line_number}: same must be 0/1 or true/false.")
            image_a = (row["image_a"] or "").strip()
            image_b = (row["image_b"] or "").strip()
            if not image_a or not image_b:
                raise ValueError(f"CSV line {line_number}: image paths cannot be empty.")
            path_a = Path(image_a)
            path_b = Path(image_b)
            if not path_a.is_absolute():
                path_a = csv_path.parent / path_a
            if not path_b.is_absolute():
                path_b = csv_path.parent / path_b
            if not path_a.is_file() or not path_b.is_file():
                raise ValueError(f"CSV line {line_number}: an image path does not exist.")
            try:
                vector_a = embed_image(path_a)
                vector_b = embed_image(path_b)
            except Exception as error:
                raise ValueError(f"CSV line {line_number}: image processing failed: {error}") from error
            pairs.append(
                PairScore(
                    similarity=float(cosine_similarity(vector_a, vector_b)),
                    same_identity=same_value in {"1", "true"},
                )
            )
    return pairs, csv_path.stem


def save_validation_result(database_path: Path, dataset_name: str, report: dict[str, Any]) -> None:
    import sqlite3
    from datetime import datetime, timezone

    database_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS validation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                threshold REAL NOT NULL,
                pair_count INTEGER NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        configured = report["configured_threshold"]
        connection.execute(
            """
            INSERT INTO validation_runs (
                dataset_name, threshold, pair_count, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                dataset_name,
                configured["threshold"],
                configured["pair_count"],
                json.dumps(report),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
