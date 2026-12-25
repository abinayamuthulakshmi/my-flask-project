"""Database connection and query helper layer supporting SQLite and MySQL."""

import sqlite3
from pathlib import Path
from typing import Any, Optional
from flask import g
from config import Config

try:
    import mysql.connector
except ImportError:
    mysql = None


def _adapt_query(sql: str, backend: str) -> str:
    """Convert SQLite '?' placeholders to MySQL '%s' when using MySQL."""
    if backend == "mysql":
        return sql.replace("?", "%s")
    return sql


def create_connection():
    """Create a standalone database connection outside or inside Flask context."""
    backend = Config.DB_BACKEND
    if backend == "mysql":
        if mysql is None:
            raise RuntimeError("mysql-connector-python is not installed.")
        conn = mysql.connector.connect(
            host=Config.MYSQL_HOST,
            port=Config.MYSQL_PORT,
            user=Config.MYSQL_USER,
            password=Config.MYSQL_PASSWORD,
            database=Config.MYSQL_DATABASE,
            charset="utf8mb4",
        )
        return conn

    db_path = Path(Config.SQLITE_DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_db():
    """Return the per-request database connection stored on Flask's `g`."""
    if "db_conn" not in g:
        g.db_conn = create_connection()
    return g.db_conn


def close_db(exception: Optional[BaseException] = None) -> None:
    """Close the per-request database connection on teardown."""
    conn = g.pop("db_conn", None)
    if conn is not None:
        conn.close()


def query_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Execute a SELECT query and return all rows as dictionaries."""
    conn = get_db()
    backend = Config.DB_BACKEND
    adapted_sql = _adapt_query(sql, backend)

    if backend == "mysql":
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(adapted_sql, params)
            return list(cursor.fetchall())
        finally:
            cursor.close()

    cursor = conn.execute(adapted_sql, params)
    rows = cursor.fetchall()
    return [dict(row) for row in rows]


def query_one(sql: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
    """Execute a SELECT query and return a single row as a dict or None."""
    conn = get_db()
    backend = Config.DB_BACKEND
    adapted_sql = _adapt_query(sql, backend)

    if backend == "mysql":
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(adapted_sql, params)
            row = cursor.fetchone()
            return dict(row) if row else None
        finally:
            cursor.close()

    cursor = conn.execute(adapted_sql, params)
    row = cursor.fetchone()
    return dict(row) if row else None


def execute_query(sql: str, params: tuple[Any, ...] = ()) -> int:
    """Execute an INSERT/UPDATE/DELETE statement, commit, and return lastrowid."""
    conn = get_db()
    backend = Config.DB_BACKEND
    adapted_sql = _adapt_query(sql, backend)

    if backend == "mysql":
        cursor = conn.cursor()
        try:
            cursor.execute(adapted_sql, params)
            conn.commit()
            return int(cursor.lastrowid or 0)
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()

    try:
        cursor = conn.execute(adapted_sql, params)
        conn.commit()
        return int(cursor.lastrowid or 0)
    except Exception:
        conn.rollback()
        raise


def init_db() -> None:
    """Initialize database tables from schema.sql and seed baseline data."""
    Config.ensure_directories()
    conn = create_connection()
    try:
        if Config.DB_BACKEND == "sqlite":
            schema_path = Config.BASE_DIR / "database" / "schema.sql"
            schema_sql = schema_path.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
            # Upgrade legacy ('en', 'ta') CHECK constraint on users.preferred_lang if present
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'users'"
            ).fetchone()
            if row and "'hi'" not in (row[0] or ""):
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        full_name TEXT NOT NULL,
                        email TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'farmer' CHECK (role IN ('farmer', 'admin')),
                        preferred_lang TEXT NOT NULL DEFAULT 'en' CHECK (preferred_lang IN ('en', 'ta', 'hi')),
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                        updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
                    );
                    INSERT INTO users_new (id, full_name, email, password_hash, role, preferred_lang, is_active, created_at, updated_at)
                    SELECT id, full_name, email, password_hash, role, preferred_lang, is_active, created_at, updated_at FROM users;
                    DROP TABLE users;
                    ALTER TABLE users_new RENAME TO users;
                    """
                )
                conn.execute("PRAGMA foreign_keys = ON;")
            conn.commit()
        else:
            schema_path = Config.BASE_DIR / "database" / "schema_mysql.sql"
            schema_sql = schema_path.read_text(encoding="utf-8")
            cursor = conn.cursor()
            try:
                for statement in schema_sql.split(";"):
                    stmt = statement.strip()
                    if stmt and not stmt.upper().startswith("CREATE DATABASE") and not stmt.upper().startswith("USE "):
                        cursor.execute(stmt)
                conn.commit()
            finally:
                cursor.close()
    finally:
        conn.close()

    from database.seed_data import seed_initial_data
    seed_initial_data()

