"""
STEP 6 - The database: user accounts and each user's saved data.

We use SQLite, a small database stored in ONE file (data/app.db).
No server to install; Python has it built in (the sqlite3 module).

Three tables:

  users         id | name | email | password_hash | salt | created_at
  transactions  id | user_id | date | amount | type | merchant | category | confidence | source | sms
  budgets       user_id | category | monthly_limit

user_id links each transaction / budget to its owner (a FOREIGN KEY), so every
user only ever sees their own data.

PASSWORDS ARE NEVER STORED. We store a "hash" instead:
  - a random "salt" is created for each user
  - PBKDF2-SHA256 mixes password + salt 100,000 times -> a long fingerprint
  - at login we repeat the same steps on the typed password and compare
A hash can't be reversed, so even someone who steals app.db can't read passwords.
The salt means two users with the same password still get different hashes.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

DB_PATH = "data/app.db"


@contextmanager
def connect():
    """Open the database, commit if everything worked, and always close it."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT NOT NULL,
            email         TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            salt          TEXT NOT NULL,
            created_at    TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS transactions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            date       TEXT NOT NULL,
            amount     REAL NOT NULL,
            type       TEXT NOT NULL,
            merchant   TEXT NOT NULL,
            category   TEXT NOT NULL,
            confidence REAL,
            source     TEXT,
            sms        TEXT
        );
        CREATE TABLE IF NOT EXISTS budgets (
            user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            category      TEXT NOT NULL,
            monthly_limit REAL NOT NULL,
            PRIMARY KEY (user_id, category)
        );
        """)


# ===========================================================================
# Accounts
# ===========================================================================
def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)                 # 32 random hex characters
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000)
    return digest.hex(), salt


def validate_signup(name, email, password, confirm):
    """Return an error message, or None if everything is fine."""
    if len(name.strip()) < 2:
        return "Please enter your name."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}", email.strip()):
        return "Please enter a valid email address."
    if len(password) < 6:
        return "Password must be at least 6 characters."
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        return "Password must contain at least one letter and one number."
    if password != confirm:
        return "Passwords do not match."
    return None


def create_user(name, email, password):
    """Returns (user_id, None) on success or (None, error message)."""
    email = email.strip().lower()
    pw_hash, salt = hash_password(password)
    try:
        with connect() as c:
            cur = c.execute(
                "INSERT INTO users (name, email, password_hash, salt, created_at) VALUES (?,?,?,?,?)",
                (name.strip(), email, pw_hash, salt, datetime.now().isoformat(timespec="seconds")))
            return cur.lastrowid, None
    except sqlite3.IntegrityError:          # UNIQUE(email) was violated
        return None, "An account with this email already exists. Please log in."


def check_login(email, password):
    """Return the user as a dict if email + password are right, else None."""
    with connect() as c:
        row = c.execute("SELECT id, name, email, password_hash, salt, created_at FROM users "
                        "WHERE email = ?", (email.strip().lower(),)).fetchone()
    if not row:
        return None
    typed_hash, _ = hash_password(password, row[4])
    # compare_digest takes the same time whether it fails early or late (safer)
    if not hmac.compare_digest(typed_hash, row[3]):
        return None
    return {"id": row[0], "name": row[1], "email": row[2], "created_at": row[5]}


def change_password(user_id, old_password, new_password):
    with connect() as c:
        email = c.execute("SELECT email FROM users WHERE id = ?", (user_id,)).fetchone()[0]
    if not check_login(email, old_password):
        return "Current password is wrong."
    if len(new_password) < 6 or not re.search(r"\d", new_password):
        return "New password must be at least 6 characters and contain a number."
    pw_hash, salt = hash_password(new_password)
    with connect() as c:
        c.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?", (pw_hash, salt, user_id))
    return None


def delete_user(user_id):
    with connect() as c:   # ON DELETE CASCADE also removes their transactions and budgets
        c.execute("DELETE FROM users WHERE id = ?", (user_id,))


def user_exists(email):
    with connect() as c:
        return c.execute("SELECT 1 FROM users WHERE email = ?", (email.lower(),)).fetchone() is not None


# ===========================================================================
# Transactions
# ===========================================================================
def _key(date, amount, merchant, txn_type, sms):
    """What makes two transactions 'the same' (used to skip duplicates)."""
    return (str(date)[:10], round(float(amount), 2), merchant, txn_type, sms or "")


def save_transactions(user_id, df, source):
    """
    Save categorized transactions. Uploading the same SMS twice won't
    double-count them. Returns (number added, number of duplicates skipped).
    """
    with connect() as c:
        existing = {_key(*r) for r in c.execute(
            "SELECT date, amount, merchant, type, sms FROM transactions WHERE user_id = ?", (user_id,))}
        rows = []
        for r in df.itertuples():
            key = _key(r.date, r.amount, r.merchant, r.type, r.sms)
            if key in existing:
                continue
            existing.add(key)
            rows.append((user_id, str(r.date)[:10], float(r.amount), r.type, r.merchant,
                         r.category, float(r.confidence), source, r.sms))
        c.executemany("INSERT INTO transactions (user_id, date, amount, type, merchant, category, "
                      "confidence, source, sms) VALUES (?,?,?,?,?,?,?,?,?)", rows)
    return len(rows), len(df) - len(rows)


def load_transactions(user_id):
    with connect() as c:
        df = pd.read_sql_query("SELECT id, date, amount, type, merchant, category, confidence, "
                               "source, sms FROM transactions WHERE user_id = ? ORDER BY date",
                               c, params=(user_id,))
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df


def update_category(user_id, merchant, category):
    """Fix the category for every transaction with this merchant."""
    with connect() as c:
        c.execute("UPDATE transactions SET category = ?, confidence = 1.0 "
                  "WHERE user_id = ? AND merchant = ?", (category, user_id, merchant))


def delete_transactions(user_id, ids=None):
    with connect() as c:
        if ids is None:
            c.execute("DELETE FROM transactions WHERE user_id = ?", (user_id,))
        else:
            c.executemany("DELETE FROM transactions WHERE user_id = ? AND id = ?",
                          [(user_id, int(i)) for i in ids])


# ===========================================================================
# Budgets
# ===========================================================================
def get_budgets(user_id):
    with connect() as c:
        return dict(c.execute("SELECT category, monthly_limit FROM budgets WHERE user_id = ?",
                              (user_id,)).fetchall())


def save_budgets(user_id, budgets):
    with connect() as c:
        c.execute("DELETE FROM budgets WHERE user_id = ?", (user_id,))
        c.executemany("INSERT INTO budgets VALUES (?,?,?)",
                      [(user_id, cat, float(v)) for cat, v in budgets.items() if v and v > 0])
