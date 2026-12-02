"""Create reproducible train, validation, and test splits for essays.csv."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = PROJECT_ROOT / "essays.csv"
DATA_DIR = PROJECT_ROOT / "data"
COPIED_CSV = DATA_DIR / "essays.csv"
LABEL_COLUMNS = ["cEXT", "cNEU", "cAGR", "cCON", "cOPN"]
ID_COLUMN = "#AUTHID"
TEXT_COLUMN = "TEXT"
SEED = 42
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15
CSV_ENCODING = "cp1252"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_source_csv() -> None:
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(f"Expected source CSV at {SOURCE_CSV}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if COPIED_CSV.exists():
        if sha256_file(SOURCE_CSV) != sha256_file(COPIED_CSV):
            raise FileExistsError(
                f"{COPIED_CSV} already exists and differs from the root CSV; "
                "preserving it instead of overwriting it."
            )
        return

    shutil.copy2(SOURCE_CSV, COPIED_CSV)


def validate_data(frame: pd.DataFrame) -> None:
    required_columns = [ID_COLUMN, TEXT_COLUMN, *LABEL_COLUMNS]
    missing_columns = [column for column in required_columns if column not in frame]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError("CSV contains no essays.")

    for column in required_columns:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"CSV contains missing or empty values in {column!r}.")

    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"CSV contains duplicate values in {ID_COLUMN!r}.")
    if frame[TEXT_COLUMN].duplicated().any():
        raise ValueError(f"CSV contains duplicate essay text in {TEXT_COLUMN!r}.")

    for column in LABEL_COLUMNS:
        values = set(frame[column].unique())
        if not values.issubset({"n", "y"}):
            raise ValueError(
                f"Unexpected values in {column!r}: {sorted(values - {'n', 'y'})}"
            )


def make_splits(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    label_matrix = np.column_stack(
        [frame[column].eq("y").to_numpy(dtype=np.int8) for column in LABEL_COLUMNS]
    )
    features = np.zeros((len(frame), 1), dtype=np.uint8)
    test_count = round(len(frame) * TEST_FRACTION)
    validation_count = round(len(frame) * VALIDATION_FRACTION)

    test_splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=test_count,
        random_state=SEED,
    )
    train_validation_indices, test_indices = next(
        test_splitter.split(features, label_matrix)
    )

    validation_splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=validation_count,
        random_state=SEED,
    )
    train_relative_indices, validation_relative_indices = next(
        validation_splitter.split(
            np.zeros((len(train_validation_indices), 1), dtype=np.uint8),
            label_matrix[train_validation_indices],
        )
    )
    train_indices = train_validation_indices[train_relative_indices]
    validation_indices = train_validation_indices[validation_relative_indices]

    all_indices = np.concatenate(
        [train_indices, validation_indices, test_indices]
    )
    if len(all_indices) != len(frame) or not np.array_equal(
        np.sort(all_indices), np.arange(len(frame))
    ):
        raise RuntimeError("Split indices do not form a complete, disjoint partition.")

    split_indices = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }
    return {
        name: frame.iloc[np.sort(indices)].reset_index(drop=True)
        for name, indices in split_indices.items()
    }


def label_counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        column: {
            "n": int(frame[column].eq("n").sum()),
            "y": int(frame[column].eq("y").sum()),
        }
        for column in LABEL_COLUMNS
    }


def build_manifest(
    splits: dict[str, pd.DataFrame], source_hash: str, total_rows: int
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "source_file": "essays.csv",
        "source_sha256": source_hash,
        "encoding": CSV_ENCODING,
        "id_column": ID_COLUMN,
        "label_columns": LABEL_COLUMNS,
        "split_method": "MultilabelStratifiedShuffleSplit",
        "random_seed": SEED,
        "requested_proportions": {
            "train": 1.0 - TEST_FRACTION - VALIDATION_FRACTION,
            "validation": VALIDATION_FRACTION,
            "test": TEST_FRACTION,
        },
        "total_rows": total_rows,
        "python_version": sys.version.split()[0],
        "package_versions": {
            "iterative-stratification": version("iterative-stratification"),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": version("scikit-learn"),
        },
        "splits": {},
    }
    for name, split_frame in splits.items():
        manifest["splits"][name] = {
            "rows": len(split_frame),
            "proportion": round(len(split_frame) / total_rows, 6),
            "label_counts": label_counts(split_frame),
            "ids": split_frame[ID_COLUMN].astype(str).tolist(),
        }
    return manifest


def main() -> None:
    copy_source_csv()
    source_hash = sha256_file(COPIED_CSV)
    frame = pd.read_csv(COPIED_CSV, encoding=CSV_ENCODING, dtype=str)
    validate_data(frame)
    splits = make_splits(frame)

    for name, split_frame in splits.items():
        output_path = DATA_DIR / f"{name}.csv"
        split_frame.to_csv(
            output_path,
            index=False,
            encoding=CSV_ENCODING,
            lineterminator="\n",
        )

    manifest = build_manifest(splits, source_hash, len(frame))
    manifest_path = DATA_DIR / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Copied source: {COPIED_CSV}")
    print(f"Source SHA-256: {source_hash}")
    for name, split_frame in splits.items():
        print(
            f"{name}: {len(split_frame)} rows "
            f"({len(split_frame) / len(frame):.2%}); "
            f"label counts: {label_counts(split_frame)}"
        )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
