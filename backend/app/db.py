"""SQLite storage for the prototype (standard library only, nothing to install)."""
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# Default: <project root>/data/app, wherever the server is started from.
DATA_DIR = Path(os.getenv("MINUTEMIND_DATA") or Path(__file__).resolve().parents[2] / "data" / "app")
DB_PATH = DATA_DIR / "app.db"
JSON_FIELDS = {"options", "roster", "turns"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  filename TEXT,
  meeting_date TEXT,
  created_at TEXT NOT NULL,
  status TEXT NOT NULL,
  stage TEXT DEFAULT '',
  error TEXT DEFAULT '',
  options TEXT DEFAULT '{}',
  roster TEXT DEFAULT '{}',
  turns TEXT DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  meeting_id TEXT NOT NULL,
  task TEXT NOT NULL,
  owner TEXT DEFAULT '',
  deadline TEXT,
  evidence TEXT DEFAULT '',
  time TEXT DEFAULT '',
  note TEXT DEFAULT '',
  needs_review INTEGER DEFAULT 0,
  status TEXT DEFAULT 'pending',
  source TEXT DEFAULT 'model',
  FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_items_meeting ON items(meeting_id);
"""

PROCESSING = ("queued", "converting", "transcribing", "diarizing", "extracting")


def init():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "meetings").mkdir(exist_ok=True)
    with conn() as c:
        c.executescript(SCHEMA)


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.execute("PRAGMA journal_mode = WAL")
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def new_id():
    return uuid.uuid4().hex[:12]


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def meeting_dir(meeting_id):
    d = DATA_DIR / "meetings" / meeting_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _meeting_from_row(r):
    m = dict(r)
    for k in JSON_FIELDS:
        m[k] = json.loads(m[k] or ("[]" if k == "turns" else "{}"))
    return m


def create_meeting(title, filename, meeting_date, options, roster=None):
    mid = new_id()
    with conn() as c:
        c.execute(
            "INSERT INTO meetings (id, title, filename, meeting_date, created_at, status, stage, options, roster)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (mid, title, filename, meeting_date, now_iso(), "queued", "Waiting in the queue",
             json.dumps(options), json.dumps(roster or {})),
        )
    return mid


def get_meeting(mid):
    with conn() as c:
        r = c.execute("SELECT * FROM meetings WHERE id = ?", (mid,)).fetchone()
    return _meeting_from_row(r) if r else None


def list_meetings():
    with conn() as c:
        rows = c.execute(
            "SELECT m.id, m.title, m.status, m.stage, m.meeting_date, m.created_at,"
            " (SELECT COUNT(*) FROM items i WHERE i.meeting_id = m.id AND i.status != 'rejected') AS n_items,"
            " (SELECT COUNT(*) FROM items i WHERE i.meeting_id = m.id AND i.status = 'approved') AS n_approved"
            " FROM meetings m ORDER BY m.created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def update_meeting(mid, **fields):
    if not fields:
        return
    cols, vals = [], []
    for k, v in fields.items():
        cols.append(f"{k} = ?")
        vals.append(json.dumps(v) if k in JSON_FIELDS else v)
    with conn() as c:
        c.execute(f"UPDATE meetings SET {', '.join(cols)} WHERE id = ?", (*vals, mid))


def delete_meeting(mid):
    with conn() as c:
        c.execute("DELETE FROM meetings WHERE id = ?", (mid,))


def mark_stuck_as_failed():
    """Jobs that were running when the server stopped can never finish: say so."""
    with conn() as c:
        c.execute(
            f"UPDATE meetings SET status = 'failed', error = 'The server restarted while this meeting was processing.'"
            f" WHERE status IN ({','.join('?' * len(PROCESSING))})", PROCESSING)


# ------------------------------------------------------------------ items

def list_items(mid):
    with conn() as c:
        rows = c.execute("SELECT * FROM items WHERE meeting_id = ? ORDER BY id", (mid,)).fetchall()
    return [dict(r) for r in rows]


def get_item(item_id):
    with conn() as c:
        r = c.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
    return dict(r) if r else None


def add_item(mid, task, owner="", deadline=None, evidence="", time="", note="", needs_review=0,
             status="pending", source="manual"):
    with conn() as c:
        cur = c.execute(
            "INSERT INTO items (meeting_id, task, owner, deadline, evidence, time, note, needs_review, status, source)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (mid, task, owner, deadline, evidence, time, note, int(needs_review), status, source))
        return cur.lastrowid


def update_item(item_id, **fields):
    if not fields:
        return
    cols = ", ".join(f"{k} = ?" for k in fields)
    with conn() as c:
        c.execute(f"UPDATE items SET {cols} WHERE id = ?", (*fields.values(), item_id))


def delete_item(item_id):
    with conn() as c:
        c.execute("DELETE FROM items WHERE id = ?", (item_id,))


def replace_model_items(mid, items):
    """Re-extraction replaces the model's items; items the user added by hand are kept."""
    with conn() as c:
        c.execute("DELETE FROM items WHERE meeting_id = ? AND source = 'model'", (mid,))
        for it in items:
            c.execute(
                "INSERT INTO items (meeting_id, task, owner, deadline, evidence, time, note, needs_review, status, source)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (mid, it["task"], it.get("owner", ""), it.get("deadline"), it.get("evidence", ""),
                 it.get("time", ""), it.get("note", ""), int(bool(it.get("needs_review"))), "pending", "model"))
