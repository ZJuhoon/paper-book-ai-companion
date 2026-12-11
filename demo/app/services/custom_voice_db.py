"""Separate SQLite store for user registered voice clone profiles."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from config import TARGET_DIR


PATH = Path(TARGET_DIR) / "dateset" / "custom_voices.sqlite3"


@contextmanager
def _connect():
    PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(PATH, timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS voices (
        name TEXT PRIMARY KEY, prompt_text TEXT NOT NULL, token_json TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    try:
        with db:
            yield db
    finally:
        db.close()


def put(name: str, prompt_text: str, token: list[int]) -> None:
    with _connect() as db:
        db.execute("""INSERT INTO voices(name, prompt_text, token_json) VALUES(?,?,?)
            ON CONFLICT(name) DO UPDATE SET prompt_text=excluded.prompt_text,
            token_json=excluded.token_json""", (name, prompt_text, json.dumps(token)))


def get(name: str) -> dict | None:
    with _connect() as db:
        row = db.execute("SELECT prompt_text, token_json FROM voices WHERE name=?", (name,)).fetchone()
    return {"text_prompt": row[0], "audio_prompt": json.loads(row[1])} if row else None


def names() -> list[str]:
    with _connect() as db:
        rows = db.execute("SELECT name FROM voices ORDER BY name").fetchall()
    return [row[0] for row in rows]
