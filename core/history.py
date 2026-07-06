"""
core/history.py
---------------
Persist analysis runs to ~/.pdfreader/sessions/YYYY-MM-DD.jsonl
Each line is one run: file, mode, model, timestamp, result summary.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


SESSION_DIR = Path.home() / ".pdfreader" / "sessions"


def _today_log() -> Path:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    return SESSION_DIR / f"{datetime.now().strftime('%Y-%m-%d')}.jsonl"


def save_run(
    file_path: str,
    mode: str,
    model: str,
    pages: int,
    mean_confidence: float,
    fields_found: int,
    summary: str,
    raw_result: str,
) -> None:
    entry: dict[str, Any] = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "file": file_path,
        "mode": mode,
        "model": model,
        "pages": pages,
        "mean_confidence": round(mean_confidence, 1),
        "fields_found": fields_found,
        "summary": summary[:400],
        "raw": raw_result[:2000],
    }
    with _today_log().open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_recent(limit: int = 20) -> list[dict[str, Any]]:
    """Load the most recent runs from all session files, newest first."""
    runs: list[dict] = []
    if not SESSION_DIR.exists():
        return runs
    for log_file in sorted(SESSION_DIR.glob("*.jsonl"), reverse=True):
        for line in reversed(log_file.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
            if len(runs) >= limit:
                return runs
    return runs
