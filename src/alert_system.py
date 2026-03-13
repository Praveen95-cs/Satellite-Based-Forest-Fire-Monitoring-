from __future__ import annotations

import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Iterable, Optional

import pandas as pd
import requests


@dataclass(frozen=True)
class EmailConfig:
    smtp_host: str
    smtp_port: int
    smtp_user: str
    smtp_password: str
    from_email: str
    to_email: str
    use_tls: bool = True


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str
    chat_id: str


def load_email_config_from_env() -> Optional[EmailConfig]:
    """
    Optional email alert configuration via environment variables:
      FIRE_ALERT_SMTP_HOST
      FIRE_ALERT_SMTP_PORT
      FIRE_ALERT_SMTP_USER
      FIRE_ALERT_SMTP_PASSWORD
      FIRE_ALERT_FROM_EMAIL
      FIRE_ALERT_TO_EMAIL
      FIRE_ALERT_USE_TLS (default true)
    """
    host = os.getenv("FIRE_ALERT_SMTP_HOST")
    port = os.getenv("FIRE_ALERT_SMTP_PORT")
    user = os.getenv("FIRE_ALERT_SMTP_USER")
    password = os.getenv("FIRE_ALERT_SMTP_PASSWORD")
    from_email = os.getenv("FIRE_ALERT_FROM_EMAIL")
    to_email = os.getenv("FIRE_ALERT_TO_EMAIL")
    if not all([host, port, user, password, from_email, to_email]):
        return None

    use_tls = os.getenv("FIRE_ALERT_USE_TLS", "true").strip().lower() in {"1", "true", "yes"}
    return EmailConfig(
        smtp_host=host,
        smtp_port=int(port),
        smtp_user=user,
        smtp_password=password,
        from_email=from_email,
        to_email=to_email,
        use_tls=use_tls,
    )


def load_telegram_config_from_env() -> Optional[TelegramConfig]:
    """
    Optional Telegram alert configuration via environment variables:
      TELEGRAM_BOT_TOKEN
      TELEGRAM_CHAT_ID
    """
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return None
    return TelegramConfig(bot_token=token, chat_id=chat_id)


def send_email_alert(subject: str, body: str, cfg: EmailConfig) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg.from_email
    msg["To"] = cfg.to_email
    msg.set_content(body)

    with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30) as server:
        if cfg.use_tls:
            server.starttls()
        server.login(cfg.smtp_user, cfg.smtp_password)
        server.send_message(msg)


def send_telegram_alert(text: str, cfg: TelegramConfig) -> None:
    url = f"https://api.telegram.org/bot{cfg.bot_token}/sendMessage"
    payload = {"chat_id": cfg.chat_id, "text": text}
    resp = requests.post(url, json=payload, timeout=20)
    resp.raise_for_status()


def format_alert_rows(rows: pd.DataFrame, max_rows: int = 10) -> str:
    cols = [c for c in ["latitude", "longitude", "brightness", "fire_probability"] if c in rows.columns]
    view = rows[cols].head(max_rows)
    return view.to_string(index=False)


def trigger_alerts(
    df: pd.DataFrame,
    probability_threshold: float = 0.9,
    email_cfg: Optional[EmailConfig] = None,
    telegram_cfg: Optional[TelegramConfig] = None,
) -> dict:
    """
    Trigger alerts for high fire risk detections.

    - Dashboard warnings are always generated via the returned summary.
    - Console alerts are always printed.
    - Email / Telegram alerts are optional and controlled via configs.
    - The effective threshold is max(probability_threshold, 0.9) to guarantee
      that external alerts are only sent for very high-risk detections.
    """
    if "fire_probability" not in df.columns:
        raise ValueError("Expected column 'fire_probability' for alerting.")

    effective_thr = max(0.9, float(probability_threshold))
    high = df[df["fire_probability"] >= effective_thr].copy()
    summary = {
        "threshold": float(effective_thr),
        "high_risk_count": int(len(high)),
        "email_sent": False,
        "telegram_sent": False,
    }

    if len(high) == 0:
        return summary

    # Console alert
    print(
        f"[ALERT] High fire risk detected: {len(high)} records "
        f"(p >= {effective_thr:.2f})"
    )
    print(format_alert_rows(high))

    subject = f"Forest Fire Alert: {len(high)} high-risk detections"
    body = (
        f"High fire risk detections: {len(high)}\n"
        f"Threshold: {effective_thr:.2f}\n\n"
        f"Top records:\n{format_alert_rows(high)}\n"
    )

    # Email alert (optional)
    if email_cfg is not None:
        try:
            send_email_alert(subject=subject, body=body, cfg=email_cfg)
            summary["email_sent"] = True
        except Exception:
            summary["email_sent"] = False

    # Telegram alert (optional)
    if telegram_cfg is not None:
        try:
            send_telegram_alert(text=body, cfg=telegram_cfg)
            summary["telegram_sent"] = True
        except Exception:
            summary["telegram_sent"] = False

    return summary


def trigger_alerts_for_many(
    frames: Iterable[pd.DataFrame],
    probability_threshold: float = 0.9,
    email_cfg: Optional[EmailConfig] = None,
    telegram_cfg: Optional[TelegramConfig] = None,
) -> list[dict]:
    return [
        trigger_alerts(
            df,
            probability_threshold=probability_threshold,
            email_cfg=email_cfg,
            telegram_cfg=telegram_cfg,
        )
        for df in frames
    ]

