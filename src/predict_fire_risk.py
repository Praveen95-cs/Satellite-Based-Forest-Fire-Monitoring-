from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load


FEATURES = ["brightness", "scan", "track"]


def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train it via: python -m src.train_model"
        )
    return load(model_path)


def load_records(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in ["latitude", "longitude"] + FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    out = df.copy()
    for c in ["latitude", "longitude"] + FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["latitude", "longitude"] + FEATURES).reset_index(drop=True)
    return out


def predict_probability(df: pd.DataFrame, model) -> np.ndarray:
    X = df[FEATURES].to_numpy(dtype=float)
    p = model.predict(X)
    return np.clip(p, 0.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict fire probability for FIRMS records.")
    parser.add_argument(
        "--data",
        default=str(Path("data") / "firms_data.csv"),
        help="Path to FIRMS CSV",
    )
    parser.add_argument(
        "--model",
        default=str(Path("models") / "fire_risk_model.pkl"),
        help="Path to trained model",
    )
    parser.add_argument(
        "--out",
        default=str(Path("data") / "firms_with_predictions.csv"),
        help="Output CSV with predictions",
    )
    args = parser.parse_args()

    df = load_records(Path(args.data))
    model = load_model(Path(args.model))
    df["fire_probability"] = predict_probability(df, model)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path.as_posix()} ({len(df):,} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
