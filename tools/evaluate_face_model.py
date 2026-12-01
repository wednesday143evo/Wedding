import argparse
import json
import os
from pathlib import Path

import numpy as np

from backend.app import vision
from backend.app.validation import evaluate_pairs, load_labelled_pairs, save_validation_result


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float32).reshape(-1)
    right = np.asarray(right, dtype=np.float32).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("Embeddings have different dimensions.")
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        raise ValueError("Embedding cannot be zero.")
    return float(np.dot(left / left_norm, right / right_norm))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure face-pair matching metrics on a labelled local CSV dataset."
    )
    parser.add_argument("csv_file", type=Path, help="CSV: image_a,image_b,same (1/0)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(os.getenv("WPF_FACE_SIMILARITY_THRESHOLD", "0.50")),
    )
    parser.add_argument("--save", action="store_true", help="Store this run in the face-index database.")
    args = parser.parse_args()
    pairs, dataset_name = load_labelled_pairs(
        args.csv_file,
        lambda path: vision.query_embedding(path),
        cosine_similarity,
    )
    report = evaluate_pairs(pairs, args.threshold)
    if args.save:
        vision.save_validation_result(vision.DATABASE_PATH, dataset_name, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
