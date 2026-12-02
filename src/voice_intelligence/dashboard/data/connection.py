import sqlite3

from ..config import DB_PATH


def get_connection(readonly=True):
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    if readonly:
        uri = DB_PATH.resolve().as_uri() + "?mode=ro"

        conn = sqlite3.connect(
            uri,
            uri=True,
            check_same_thread=False
        )
    else:
        conn = sqlite3.connect(
            str(DB_PATH),
            check_same_thread=False
        )

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    if readonly:
        conn.execute("PRAGMA query_only = ON")

    return conn
