class BaseRepository:

    def __init__(self, connection):
        self.conn = connection

    def fetch_all(self, query, params=()):
        rows = self.conn.execute(
            query, params
        ).fetchall()

        return [dict(row) for row in rows]

    def fetch_one(self, query, params=()):
        row = self.conn.execute(
            query, params
        ).fetchone()

        return dict(row) if row else None
