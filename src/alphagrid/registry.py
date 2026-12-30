"""Local SQLite run index (no cloud accounts, credentials, or trading)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def register_run(db_path: Path, report_path: Path, summary: dict) -> None:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY,
            timestamp_utc TEXT NOT NULL,
            report_path TEXT NOT NULL UNIQUE,
            asset_symbols TEXT NOT NULL,
            models TEXT NOT NULL,
            folds INTEGER NOT NULL
        )''')
        connection.execute('''INSERT OR REPLACE INTO runs
            (timestamp_utc, report_path, asset_symbols, models, folds) VALUES (?, ?, ?, ?, ?)''',
            (datetime.now(timezone.utc).isoformat(), str(Path(report_path).resolve()),
             json.dumps(summary["assets"]), json.dumps(list(summary["models"])), summary["fold_count"]))


def list_runs(db_path: Path) -> list[dict]:
    if not Path(db_path).is_file():
        return []
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 200").fetchall()
    return [dict(row) for row in rows]
