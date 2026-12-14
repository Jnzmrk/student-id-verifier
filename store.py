"""Small SQLite store of verified students, used to stop one ID being used for many discounts.

What is stored per account: name, school, academic year (or the entry year read from the ID number),
the year the verification is valid for, and a keyed hash of the ID number. The raw ID number and the
photos are never stored. The hash uses a secret (ID_HASH_PEPPER), so a stolen database can't be
checked against guessed ID numbers.

For production, swap SQLite for your own database. The functions here are the whole interface."""
import hashlib
import hmac
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

import config
from extractor import norm, similar

DB_PATH = os.getenv("STUDENT_DB", os.path.join(os.path.dirname(__file__), "data", "verified_students.db"))
PEPPER = os.getenv("ID_HASH_PEPPER", "")
RETENTION_DAYS = int(os.getenv("RECORD_RETENTION_DAYS", "730"))   # purge records older than this
SAME_SCHOOL_RATIO = 0.6
_lock = threading.Lock()

SCHEMA = """CREATE TABLE IF NOT EXISTS verified_students (
    account_id        TEXT PRIMARY KEY,
    full_name         TEXT,
    school            TEXT,
    academic_year     TEXT,      -- as printed on the card, if any
    entry_year        INTEGER,   -- from the ID number, for schools with a numbering rule
    year_basis        TEXT,      -- 'printed' or 'id_prefix'
    verified_for_year TEXT NOT NULL,
    id_fingerprint    TEXT NOT NULL,
    verified_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fp ON verified_students(id_fingerprint);"""


def enabled():
    return bool(PEPPER)


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def fingerprint(student_id):
    """Keyed hash of the ID number. The same number always gives the same value."""
    return hmac.new(PEPPER.encode(), norm(student_id).encode(), hashlib.sha256).hexdigest()


def find_conflict(student_id, school, account_id):
    """Another account already verified this year with the same ID number at the same school.
    Different schools can reuse an ID number, so the school is compared too. If either school
    is unknown the match counts, because that is the safer choice against abuse."""
    with _lock, _conn() as c:
        rows = c.execute("SELECT * FROM verified_students WHERE id_fingerprint=? AND account_id<>? "
                         "AND verified_for_year=?",
                         (fingerprint(student_id), account_id, config.CURRENT_ACADEMIC_YEAR)).fetchall()
    for r in rows:
        if not school or not r["school"] or similar(school, r["school"]) >= SAME_SCHOOL_RATIO:
            return r["account_id"]
    return None


def save(account_id, fields, entry_year=None):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO verified_students VALUES (?,?,?,?,?,?,?,?,?)", (
            account_id, fields["full_name"], fields["school"], fields["academic_year"], entry_year,
            "printed" if fields["academic_year"] else "id_prefix",
            config.CURRENT_ACADEMIC_YEAR, fingerprint(fields["student_id"]), now))


def status(account_id):
    """Is this account eligible right now? Verification only counts for the academic year it was done in."""
    with _lock, _conn() as c:
        r = c.execute("SELECT * FROM verified_students WHERE account_id=?", (account_id,)).fetchone()
    if not r:
        return {"eligible": False, "reason": "NOT_VERIFIED"}
    if r["verified_for_year"] != config.CURRENT_ACADEMIC_YEAR:
        return {"eligible": False, "reason": "REVERIFY_REQUIRED", "verified_for_year": r["verified_for_year"]}
    return {"eligible": True, "school": r["school"], "academic_year": r["academic_year"],
            "verified_for_year": r["verified_for_year"], "verified_at": r["verified_at"]}


def delete(account_id):
    """Remove a record (account deletion or a privacy request)."""
    with _lock, _conn() as c:
        return c.execute("DELETE FROM verified_students WHERE account_id=?", (account_id,)).rowcount > 0


def purge_old():
    cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat(timespec="seconds")
    with _lock, _conn() as c:
        return c.execute("DELETE FROM verified_students WHERE verified_at<?", (cutoff,)).rowcount
