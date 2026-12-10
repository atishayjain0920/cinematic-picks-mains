"""Feedback pipeline for ingesting real-time implicit and explicit user interactions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from utils.config import CONFIG
from utils.logger import LOGGER

ALLOWED_EVENT_TYPES = {"click", "rating", "view", "dismiss", "impression"}
EVENT_IMPLICIT_WEIGHTS = {
    "rating": 0.0,  # uses explicit payload["rating"]
    "view": 3.5,
    "click": 3.0,
    "impression": 2.5,
    "dismiss": 1.0,
}


class FeedbackPipeline:
    """Ingests, validates, deduplicates, and preprocesses user interactions for future retraining."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = output_dir or (CONFIG.datasets_dir / "feedback")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_file = self.output_dir / "user_feedback.jsonl"
        self._recent_keys: set[tuple[int, int, str]] = set()

    def validate_event(
        self,
        user_id: int,
        movie_id: int,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate feedback event schema and value ranges."""
        if int(user_id) < 0:
            raise ValueError(f"user_id must be non-negative, got {user_id}")
        if int(movie_id) <= 0:
            raise ValueError(f"movie_id must be positive, got {movie_id}")
        norm_type = str(event_type).strip().lower()
        if norm_type not in ALLOWED_EVENT_TYPES:
            raise ValueError(f"Invalid event_type '{event_type}'. Allowed: {sorted(ALLOWED_EVENT_TYPES)}")

        clean_payload = dict(payload or {})
        if norm_type == "rating":
            if "rating" not in clean_payload:
                raise ValueError("Rating feedback events must include payload['rating'].")
            rating_val = float(clean_payload["rating"])
            if not (0.5 <= rating_val <= 5.0):
                raise ValueError(f"Feedback rating must be in [0.5, 5.0], got {rating_val}")
            clean_payload["rating"] = rating_val

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": int(user_id),
            "movie_id": int(movie_id),
            "event_type": norm_type,
            "payload": clean_payload,
        }

    def log_event(self, user_id: int, movie_id: int, event_type: str, payload: dict[str, Any] | None = None) -> bool:
        """Validate and append non-duplicate user interaction event to feedback log file."""
        event = self.validate_event(user_id, movie_id, event_type, payload)
        dedup_key = (event["user_id"], event["movie_id"], event["event_type"])
        if event["event_type"] != "rating" and dedup_key in self._recent_keys:
            LOGGER.info(f"Skipped duplicate feedback event: {dedup_key}")
            return False
        self._recent_keys.add(dedup_key)

        with self.feedback_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        LOGGER.info(f"Feedback event logged: user={event['user_id']}, movie={event['movie_id']}, type={event['event_type']}")
        return True

    def preprocess_feedback(self, valid_movie_ids: set[int] | None = None) -> pd.DataFrame:
        """Load, validate, deduplicate, and convert JSONL feedback into training-ready records.

        Does NOT automatically retrain or overwrite production artifacts.
        """
        columns = ["userid", "movie_id", "rating", "event_type", "timestamp"]
        if not self.feedback_file.exists():
            return pd.DataFrame(columns=columns)

        rows: list[dict[str, Any]] = []
        with self.feedback_file.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                    uid = int(rec["user_id"])
                    mid = int(rec["movie_id"])
                    etype = str(rec["event_type"]).strip().lower()
                    if uid < 0 or mid <= 0 or etype not in ALLOWED_EVENT_TYPES:
                        continue
                    if valid_movie_ids is not None and mid not in valid_movie_ids:
                        continue
                    payload = rec.get("payload") or {}
                    if etype == "rating":
                        rating_val = float(payload["rating"])
                        if not (0.5 <= rating_val <= 5.0):
                            continue
                    else:
                        rating_val = EVENT_IMPLICIT_WEIGHTS[etype]
                    ts = int(datetime.fromisoformat(str(rec["timestamp"])).timestamp())
                    rows.append(
                        {
                            "userid": uid,
                            "movie_id": mid,
                            "rating": rating_val,
                            "event_type": etype,
                            "timestamp": ts,
                        }
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    continue

        if not rows:
            return pd.DataFrame(columns=columns)

        df = pd.DataFrame(rows).sort_values("timestamp")
        df = df.drop_duplicates(subset=["userid", "movie_id"], keep="last").reset_index(drop=True)
        df["userid"] = df["userid"].astype("int32")
        df["movie_id"] = df["movie_id"].astype("int32")
        df["rating"] = df["rating"].astype("float32")
        df["timestamp"] = df["timestamp"].astype("int64")
        return df
