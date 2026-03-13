from __future__ import annotations

"""
Automated daily wildfire monitoring report generator.

Generates a concise PDF report with:
  - total detections
  - highest-risk regions
  - simple trend summaries
"""

import datetime as dt
from pathlib import Path
from typing import Optional

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

from .fire_analytics import (
    REGION_BBOXES,
    brightness_trend,
    fires_by_region,
    fires_over_time,
)


def summarize_regions(df: pd.DataFrame, top_k: int = 3) -> str:
    per_region = fires_by_region(df)
    if per_region.empty:
        return "No regional information available."
    per_region = per_region.sort_values("count", ascending=False).head(top_k)
    lines = [f"{row.region}: {row.count} detections" for row in per_region.itertuples()]
    return "\n".join(lines)


def _write_wrapped(c: canvas.Canvas, text: str, x: float, y: float, max_width: float, leading: float = 14):
    from reportlab.pdfbase.pdfmetrics import stringWidth

    lines = []
    for raw_line in text.splitlines():
        words = raw_line.split()
        current = []
        while words:
            current.append(words.pop(0))
            w = stringWidth(" ".join(current), "Helvetica", 10)
            if w > max_width and len(current) > 1:
                lines.append(" ".join(current[:-1]))
                current = current[-1:]
        if current:
            lines.append(" ".join(current))

    for line in lines:
        c.drawString(x, y, line)
        y -= leading
    return y


def generate_daily_report(
    data_path: Path = Path("data") / "firms_data.csv",
    output_dir: Path = Path("reports"),
    as_of: Optional[dt.date] = None,
) -> Path:
    if as_of is None:
        as_of = dt.date.today()

    df = pd.read_csv(data_path)
    total = len(df)

    time_stats = fires_over_time(df)
    region_stats = fires_by_region(df)
    bright_stats = brightness_trend(df)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"fire_report_{as_of:%Y_%m_%d}.pdf"

    c = canvas.Canvas(str(out_path), pagesize=A4)
    width, height = A4

    margin_x = 2 * cm
    y = height - 2 * cm

    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin_x, y, "Daily Wildfire Monitoring Report")
    y -= 24

    c.setFont("Helvetica", 11)
    c.drawString(margin_x, y, f"As of: {as_of.isoformat()}")
    y -= 24

    # Section: Summary
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin_x, y, "1. Summary")
    y -= 18
    c.setFont("Helvetica", 10)
    summary_text = f"Total FIRMS detections in current snapshot: {total:,}"
    y = _write_wrapped(c, summary_text, margin_x, y, max_width=width - 2 * margin_x)
    y -= 12

    # Section: Highest-risk regions (based on detection counts)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin_x, y, "2. Highest activity regions")
    y -= 18
    c.setFont("Helvetica", 10)
    region_text = summarize_regions(df)
    y = _write_wrapped(c, region_text, margin_x, y, max_width=width - 2 * margin_x)
    y -= 12

    # Section: Fire counts over time
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin_x, y, "3. Fire counts over time")
    y -= 18
    c.setFont("Helvetica", 10)
    if time_stats.empty:
        y = _write_wrapped(
            c,
            "No temporal information available (missing acquisition timestamps).",
            margin_x,
            y,
            max_width=width - 2 * margin_x,
        )
    else:
        last = time_stats.tail(5)
        lines = [
            f"{row.event_date}: {int(row.count)} detections" for row in last.itertuples()
        ]
        y = _write_wrapped(c, "\n".join(lines), margin_x, y, max_width=width - 2 * margin_x)
    y -= 12

    # Section: Brightness trends
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin_x, y, "4. Brightness trend (recent)")
    y -= 18
    c.setFont("Helvetica", 10)
    if bright_stats.empty:
        y = _write_wrapped(
            c,
            "No brightness trend computed (missing timestamps or brightness).",
            margin_x,
            y,
            max_width=width - 2 * margin_x,
        )
    else:
        last_b = bright_stats.tail(5)
        lines = [
            f"{row.event_date}: mean brightness {row.mean_brightness:.1f}"
            for row in last_b.itertuples()
        ]
        y = _write_wrapped(c, "\n".join(lines), margin_x, y, max_width=width - 2 * margin_x)

    c.showPage()
    c.save()
    return out_path


def main() -> int:
    out_path = generate_daily_report()
    print(f"Generated report at {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

