"""Persistent local cache for imported book text and page metadata."""

from __future__ import annotations

import json
import hashlib
from contextlib import contextmanager
from pathlib import Path
import sqlite3


PATH = Path(__file__).resolve().parents[1] / "dateset" / "library.sqlite3"


@contextmanager
def _connect():
    PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(PATH, timeout=10)
    db.execute("PRAGMA busy_timeout=10000")
    db.execute("""CREATE TABLE IF NOT EXISTS books (
        slug TEXT PRIMARY KEY, source_signature TEXT NOT NULL,
        pages_json TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS recognitions (
        slug TEXT NOT NULL, page INTEGER NOT NULL, image_hash TEXT NOT NULL,
        cell_x INTEGER NOT NULL, cell_y INTEGER NOT NULL, result_json TEXT NOT NULL,
        PRIMARY KEY(slug,page,image_hash,cell_x,cell_y)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS page_objects (
        slug TEXT NOT NULL, page INTEGER NOT NULL, image_hash TEXT NOT NULL,
        model TEXT NOT NULL, objects_json TEXT NOT NULL,
        PRIMARY KEY(slug,page,image_hash,model)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS source_visual_hints (
        image_hash TEXT NOT NULL, model TEXT NOT NULL, hint TEXT NOT NULL,
        PRIMARY KEY(image_hash,model)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS reading_history (
        book_id TEXT PRIMARY KEY, read_count INTEGER NOT NULL DEFAULT 0,
        last_read_at TEXT NOT NULL
    )""")
    try:
        with db:
            yield db
    finally:
        db.close()


def reading_stats() -> dict[str, dict]:
    with _connect() as db:
        rows = db.execute("SELECT book_id, read_count, last_read_at FROM reading_history").fetchall()
    return {book_id: {"read_count": count, "last_read_at": last_read_at}
            for book_id, count, last_read_at in rows}


def record_read(book_id: str) -> None:
    with _connect() as db:
        db.execute("""INSERT INTO reading_history(book_id, read_count, last_read_at)
            VALUES(?, 1, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            ON CONFLICT(book_id) DO UPDATE SET
            read_count=read_count+1,
            last_read_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now')""", (book_id,))


def delete_generated_book(book_id: str) -> None:
    with _connect() as db:
        db.execute("DELETE FROM reading_history WHERE book_id=?", (book_id,))
        db.execute("DELETE FROM recognitions WHERE slug=?", (book_id,))
        db.execute("DELETE FROM page_objects WHERE slug=?", (book_id,))


def get(slug: str, source_signature: str) -> list[dict] | None:
    with _connect() as db:
        row = db.execute("SELECT pages_json FROM books WHERE slug=? AND source_signature=?",
                         (slug, source_signature)).fetchone()
    return json.loads(row[0]) if row else None


def put(slug: str, source_signature: str, pages: list[dict]) -> None:
    with _connect() as db:
        db.execute("""INSERT INTO books(slug,source_signature,pages_json) VALUES(?,?,?)
            ON CONFLICT(slug) DO UPDATE SET source_signature=excluded.source_signature,
            pages_json=excluded.pages_json, updated_at=CURRENT_TIMESTAMP""",
            (slug, source_signature, json.dumps(pages, ensure_ascii=False)))


def delete(slug: str) -> None:
    with _connect() as db:
        db.execute("DELETE FROM books WHERE slug=?", (slug,))
        db.execute("DELETE FROM recognitions WHERE slug=?", (slug,))
        db.execute("DELETE FROM page_objects WHERE slug=?", (slug,))


def get_page_objects(slug: str, page: int, image_hash: str, model: str) -> list[dict] | None:
    with _connect() as db:
        row = db.execute("""SELECT objects_json FROM page_objects
            WHERE slug=? AND page=? AND image_hash=? AND model=?""",
            (slug, page, image_hash, model)).fetchone()
    return json.loads(row[0]) if row else None


def put_page_objects(slug: str, page: int, image_hash: str, model: str,
                     objects: list[dict]) -> None:
    with _connect() as db:
        db.execute("""INSERT OR REPLACE INTO page_objects
            (slug,page,image_hash,model,objects_json) VALUES(?,?,?,?,?)""",
            (slug, page, image_hash, model, json.dumps(objects, ensure_ascii=False)))


def clear_recognitions_for_image(slug: str, page: int, image_hash: str) -> None:
    """Discard click answers from before a refreshed object index."""
    with _connect() as db:
        db.execute("DELETE FROM recognitions WHERE slug=? AND page=? AND image_hash=?",
                   (slug, page, image_hash))


def get_source_visual_hint(image: bytes, model: str) -> str | None:
    with _connect() as db:
        row = db.execute('SELECT hint FROM source_visual_hints WHERE image_hash=? AND model=?',
                         (hashlib.sha256(image).hexdigest(), model)).fetchone()
    return row[0] if row else None


def put_source_visual_hint(image: bytes, model: str, hint: str) -> None:
    with _connect() as db:
        db.execute('INSERT OR REPLACE INTO source_visual_hints(image_hash,model,hint) VALUES(?,?,?)',
                   (hashlib.sha256(image).hexdigest(), model, hint))


def get_recognition(slug: str, page: int, image_hash: str, cell_x: int, cell_y: int) -> dict | None:
    with _connect() as db:
        row = db.execute("""SELECT result_json FROM recognitions
            WHERE slug=? AND page=? AND image_hash=? AND cell_x=? AND cell_y=?""",
            (slug, page, image_hash, cell_x, cell_y)).fetchone()
    return json.loads(row[0]) if row else None


def put_recognition(slug: str, page: int, image_hash: str, cell_x: int, cell_y: int,
                    result: dict) -> None:
    with _connect() as db:
        db.execute("""INSERT OR REPLACE INTO recognitions
            (slug,page,image_hash,cell_x,cell_y,result_json) VALUES(?,?,?,?,?,?)""",
            (slug, page, image_hash, cell_x, cell_y, json.dumps(result, ensure_ascii=False)))
