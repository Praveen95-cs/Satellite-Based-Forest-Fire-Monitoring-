from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
import requests


DEFAULT_FIRMS_URL = (
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/c6.1/csv/MODIS_C6_1_Global_24h.csv"
)


def download_firms_csv(url: str, timeout_s: int = 60) -> bytes:
    resp = requests.get(url, timeout=timeout_s)
    resp.raise_for_status()
    return resp.content


def save_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def validate_and_normalize(df: pd.DataFrame) -> pd.DataFrame:
    required = ["latitude", "longitude", "brightness", "scan", "track", "confidence"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Preserve temporal columns if present for analytics.
    extra_cols = [c for c in ["acq_date", "acq_time"] if c in df.columns]
    out = df[required + extra_cols].copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=required).reset_index(drop=True)
    return out


def fetch_and_save(url: str, output_csv: Path) -> pd.DataFrame:
    raw = download_firms_csv(url=url)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_csv.write_bytes(raw)

    df = pd.read_csv(output_csv)
    df = validate_and_normalize(df)
    df.to_csv(output_csv, index=False)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Download NASA FIRMS active fire CSV.")
    parser.add_argument("--url", default=DEFAULT_FIRMS_URL, help="FIRMS CSV URL")
    parser.add_argument(
        "--out",
        default=str(Path("data") / "firms_data.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    started = dt.datetime.now(dt.timezone.utc)
    df = fetch_and_save(url=args.url, output_csv=out_path)
    finished = dt.datetime.now(dt.timezone.utc)

    print(
        f"Saved {len(df):,} records to {out_path.as_posix()} "
        f"(elapsed: {(finished - started).total_seconds():.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
