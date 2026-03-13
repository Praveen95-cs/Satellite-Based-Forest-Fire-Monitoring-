from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


FEATURES = ["brightness", "scan", "track"]
LABEL = "confidence"


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    needed = FEATURES + [LABEL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    df = df[needed].copy()
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=needed).reset_index(drop=True)
    return df


def confidence_to_probability(conf: np.ndarray) -> np.ndarray:
    """
    NASA FIRMS 'confidence' is commonly 0-100 (or may be categorical in some products).
    For a simple research baseline, we map numeric confidence into [0, 1] as a proxy target.
    """
    conf = np.asarray(conf, dtype=float)
    conf = np.clip(conf, 0.0, 100.0)
    return conf / 100.0


def train_random_forest(df: pd.DataFrame, n_estimators: int, random_state: int) -> dict:
    X = df[FEATURES].to_numpy(dtype=float)
    y = confidence_to_probability(df[LABEL].to_numpy())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    pred = np.clip(model.predict(X_test), 0.0, 1.0)
    metrics = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    return {"model": model, "metrics": metrics}


def save_model(model, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dump(model, out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train RandomForest fire risk model.")
    parser.add_argument(
        "--data",
        default=str(Path("data") / "firms_data.csv"),
        help="Path to FIRMS CSV",
    )
    parser.add_argument(
        "--out",
        default=str(Path("models") / "fire_risk_model.pkl"),
        help="Output model path",
    )
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    df = load_dataset(Path(args.data))
    result = train_random_forest(
        df, n_estimators=args.n_estimators, random_state=args.random_state
    )
    save_model(result["model"], Path(args.out))

    m = result["metrics"]
    print(f"Saved model to {args.out}")
    print(f"MAE={m['mae']:.4f}  R2={m['r2']:.4f}  n_train={m['n_train']}  n_test={m['n_test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
