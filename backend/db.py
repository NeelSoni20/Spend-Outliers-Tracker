"""Database abstraction supporting PostgreSQL (DATABASE_URL) and local SQLite."""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
import ssl
from contextlib import contextmanager
from typing import Iterator, Optional
from urllib.parse import parse_qs, urlparse

import pandas as pd

DEFAULT_SQLITE_PATH = os.path.join(os.path.dirname(__file__), "data", "spend_outlier.db")


def _database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def is_postgres() -> bool:
    url = _database_url().lower()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def get_db_backend_name() -> str:
    return "postgres" if is_postgres() else "sqlite"


def _sqlite_path() -> str:
    return os.getenv("SQLITE_DB_PATH", DEFAULT_SQLITE_PATH).strip() or DEFAULT_SQLITE_PATH


def _open_pg_connection():
    import pg8000.dbapi

    raw_url = _database_url()
    if raw_url.startswith("postgres://"):
        raw_url = "postgresql://" + raw_url[len("postgres://") :]

    parsed = urlparse(raw_url)
    query = parse_qs(parsed.query)
    sslmode = (query.get("sslmode") or [""])[0].lower()

    ssl_context = None
    if sslmode in ("require", "verify-ca", "verify-full") or (
        parsed.hostname and parsed.hostname not in ("localhost", "127.0.0.1")
    ):
        ssl_context = ssl.create_default_context()

    return pg8000.dbapi.connect(
        user=parsed.username or "postgres",
        password=parsed.password or "",
        host=parsed.hostname or "localhost",
        port=parsed.port or 5432,
        database=(parsed.path or "/postgres").lstrip("/") or "postgres",
        ssl_context=ssl_context,
        timeout=15,
    )


@contextmanager
def get_conn() -> Iterator[tuple[object, str]]:
    if is_postgres():
        conn = _open_pg_connection()
        try:
            yield conn, "%s"
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        db_path = _sqlite_path()
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        try:
            yield conn, "?"
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def _q(sql: str, placeholder: str) -> str:
    return sql if placeholder == "?" else sql.replace("?", "%s")


def init_db() -> None:
    with get_conn() as (conn, _):
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                monthly_budget DOUBLE PRECISION NOT NULL DEFAULT 15000,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                date TEXT NOT NULL,
                amount DOUBLE PRECISION NOT NULL,
                merchant TEXT NOT NULL,
                category TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_transactions_user_date
            ON transactions (user_id, date)
            """
        )
        cur.close()


def _row_to_user(row) -> Optional[dict]:
    if not row:
        return None
    return {
        "id": str(row[0]),
        "name": str(row[1]),
        "email": str(row[2]),
        "password_hash": str(row[3]),
        "monthly_budget": float(row[4]),
        "created_at": str(row[5]),
    }


def get_user_by_email(email: str) -> Optional[dict]:
    clean_email = email.strip().lower()
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q(
                "SELECT id, name, email, password_hash, monthly_budget, created_at FROM users WHERE email = ?",
                ph,
            ),
            (clean_email,),
        )
        row = cur.fetchone()
        cur.close()
        return _row_to_user(row)


def get_user_by_id(user_id: str) -> Optional[dict]:
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q(
                "SELECT id, name, email, password_hash, monthly_budget, created_at FROM users WHERE id = ?",
                ph,
            ),
            (user_id,),
        )
        row = cur.fetchone()
        cur.close()
        return _row_to_user(row)


def create_user(
    user_id: str,
    name: str,
    email: str,
    password_hash: str,
    monthly_budget: float,
) -> dict:
    created_at = dt.datetime.now(dt.timezone.utc).isoformat()
    clean_email = email.strip().lower()
    clean_name = name.strip()
    safe_budget = max(500.0, round(float(monthly_budget), 2))
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q(
                """
                INSERT INTO users (id, name, email, password_hash, monthly_budget, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ph,
            ),
            (user_id, clean_name, clean_email, password_hash, safe_budget, created_at),
        )
        cur.close()
    return {
        "id": user_id,
        "name": clean_name,
        "email": clean_email,
        "monthly_budget": safe_budget,
        "created_at": created_at,
    }


def update_user_budget(user_id: str, monthly_budget: float) -> Optional[dict]:
    safe_budget = max(500.0, round(float(monthly_budget), 2))
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q("UPDATE users SET monthly_budget = ? WHERE id = ?", ph),
            (safe_budget, user_id),
        )
        cur.close()
    return get_user_by_id(user_id)


def list_user_transactions(user_id: str) -> pd.DataFrame:
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q(
                """
                SELECT id, date, amount, merchant, category, created_at
                FROM transactions
                WHERE user_id = ?
                ORDER BY date ASC, created_at ASC
                """,
                ph,
            ),
            (user_id,),
        )
        rows = cur.fetchall()
        cur.close()

    if not rows:
        return pd.DataFrame(columns=["id", "date", "amount", "merchant", "category"])

    df = pd.DataFrame(
        rows,
        columns=["id", "date", "amount", "merchant", "category", "created_at"],
    )
    df["id"] = df["id"].astype(str)
    df["date"] = df["date"].astype(str)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["merchant"] = df["merchant"].astype(str)
    df["category"] = df["category"].fillna("Other").astype(str)
    return df[["id", "date", "amount", "merchant", "category"]]


def insert_transaction(
    user_id: str,
    tx_id: str,
    date: str,
    amount: float,
    merchant: str,
    category: str,
) -> None:
    created_at = dt.datetime.now(dt.timezone.utc).isoformat()
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q(
                """
                INSERT INTO transactions (id, user_id, date, amount, merchant, category, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ph,
            ),
            (tx_id, user_id, date, round(float(amount), 2), merchant, category, created_at),
        )
        cur.close()


def delete_user_transaction(user_id: str, tx_id: str) -> bool:
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q("DELETE FROM transactions WHERE id = ? AND user_id = ?", ph),
            (tx_id, user_id),
        )
        deleted = (cur.rowcount or 0) > 0
        cur.close()
        return deleted


def clear_user_transactions(user_id: str) -> int:
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        cur.execute(
            _q("DELETE FROM transactions WHERE user_id = ?", ph),
            (user_id,),
        )
        count = int(cur.rowcount or 0)
        cur.close()
        return count


def insert_transactions_bulk(user_id: str, rows: list[dict]) -> int:
    if not rows:
        return 0
    base_time = dt.datetime.now(dt.timezone.utc)
    with get_conn() as (conn, ph):
        cur = conn.cursor()
        for idx, row in enumerate(rows):
            created_at = (base_time + dt.timedelta(microseconds=idx)).isoformat()
            cur.execute(
                _q(
                    """
                    INSERT INTO transactions (id, user_id, date, amount, merchant, category, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    ph,
                ),
                (
                    str(row["id"]),
                    user_id,
                    str(row["date"]),
                    round(float(row["amount"]), 2),
                    str(row["merchant"]),
                    str(row["category"]),
                    created_at,
                ),
            )
        cur.close()
    return len(rows)
