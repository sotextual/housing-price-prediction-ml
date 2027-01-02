"""Reproducible holdout evaluation on a user-supplied labeled Ames housing CSV."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["GrLivArea", "YearBuilt", "BedroomAbvGr", "FullBath", "LotArea"]
TARGET = "SalePrice"


def evaluate(path: Path, seed: int = 42) -> dict:
    raw = path.read_bytes()
    required = {"Id", TARGET, *FEATURES}
    # Read the header as data before pandas silently renames duplicates (e.g. SalePrice.1).
    header = pd.read_csv(io.BytesIO(raw), header=None, nrows=1, dtype=str, na_filter=False).iloc[0]
    duplicates = required.intersection(header[header.duplicated()])
    if duplicates:
        raise ValueError(f"Duplicate required columns: {', '.join(sorted(duplicates))}")
    data = pd.read_csv(io.BytesIO(raw))
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if len(data) < 12:
        raise ValueError("At least 12 labeled properties are required")
    if data["Id"].isna().any() or data["Id"].duplicated().any():
        raise ValueError("Property IDs must be present and unique")
    y = pd.to_numeric(data[TARGET], errors="raise")
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("SalePrice must be finite and positive")
    X = data[FEATURES].apply(pd.to_numeric, errors="raise")
    if np.isinf(X).any().any():
        raise ValueError("Features cannot contain infinity")
    train, validation = train_test_split(
        np.arange(len(data)), test_size=0.25, random_state=seed
    )
    if X.iloc[train].isna().all().any():
        raise ValueError("Each feature needs an observed training value")
    models = {
        "median": DummyRegressor(strategy="median"),
        "decision_tree": DecisionTreeRegressor(max_depth=6, random_state=seed),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1),
    }
    scores = {}
    for name, model in models.items():
        pipeline = make_pipeline(SimpleImputer(strategy="median"), model)
        pipeline.fit(X.iloc[train], y.iloc[train])
        predictions = pipeline.predict(X.iloc[validation])
        scores[name] = {
            "mae_usd": float(mean_absolute_error(y.iloc[validation], predictions)),
            "r2": float(r2_score(y.iloc[validation], predictions, force_finite=True)),
        }
    held_out_ids = sorted(str(value) for value in data.iloc[validation]["Id"])
    return {
        "schema_version": 1,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(data),
        "features": FEATURES,
        "target": TARGET,
        "seed": seed,
        "split": {"train": len(train), "validation": len(validation),
                  "validation_id_sha256": hashlib.sha256(
                      json.dumps(held_out_ids, separators=(",", ":")).encode()
                  ).hexdigest()},
        "versions": {"pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "metrics": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = json.dumps(evaluate(args.csv, args.seed), indent=2, allow_nan=False) + "\n"
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.out:
        with args.out.open("x", encoding="utf-8") as output:
            output.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
