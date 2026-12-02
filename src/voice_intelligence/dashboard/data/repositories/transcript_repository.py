
from .base import BaseRepository


class TranscriptRepository(BaseRepository):

    def _build_segment_filters(
        self,
        audio_file_id=None,
        search=None,
        speaker_id=None,
        speaker_type=None,
        alignment_status=None,
    ):
        conditions = []
        params = []

        if audio_file_id is not None:
            conditions.append("ts.audio_file_id = ?")
            params.append(audio_file_id)

        if search:
            conditions.append("""
                (
                    ts.text LIKE ?
                    OR EXISTS (
                        SELECT 1
                        FROM transcript_words tw
                        WHERE tw.segment_id = ts.id
                        AND tw.word LIKE ?
                    )
                )
            """)
            params.extend([f"%{search}%"] * 2)

        if speaker_id:
            if speaker_type == "local":
                conditions.append("""
                    EXISTS (
                        SELECT 1
                        FROM transcript_words tw
                        WHERE tw.segment_id = ts.id
                        AND tw.local_speaker_id = ?
                    )
                """)
            elif speaker_type == "global":
                conditions.append("""
                    EXISTS (
                        SELECT 1
                        FROM transcript_words tw
                        WHERE tw.segment_id = ts.id
                        AND tw.global_speaker_id = ?
                    )
                """)
            else:
                raise ValueError("Invalid speaker_type")

            params.append(speaker_id)

        if alignment_status:
            conditions.append("""
                EXISTS (
                    SELECT 1
                    FROM transcript_words tw
                    WHERE tw.segment_id = ts.id
                    AND tw.alignment_status = ?
                )
            """)
            params.append(alignment_status)

        where = (
            " AND ".join(conditions)
            if conditions else "1=1"
        )

        return where, params

    def list_segments(
        self,
        audio_file_id=None,
        limit=None,
        search=None,
        speaker_id=None,
        speaker_type=None,
        alignment_status=None,
        offset=0,
    ):

        where, params = self._build_segment_filters(
            audio_file_id=audio_file_id,
            search=search,
            speaker_id=speaker_id,
            speaker_type=speaker_type,
            alignment_status=alignment_status,
        )

        query = f"""
            SELECT
                ts.id,
                ts.audio_file_id,
                af.source_file,
                ts.segment_index,
                ts.start_seconds,
                ts.end_seconds,
                ts.text,

                (
                    SELECT COUNT(*)
                    FROM transcript_words tw
                    WHERE tw.segment_id = ts.id
                ) AS word_count,

                (
                    SELECT COUNT(*)
                    FROM transcript_words tw
                    WHERE tw.segment_id = ts.id
                    AND tw.global_speaker_id IS NOT NULL
                ) AS attributed_word_count

            FROM transcript_segments ts

            JOIN audio_files af
                ON af.id = ts.audio_file_id

            WHERE {where}

            ORDER BY af.source_file, ts.segment_index
        """

        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([max(1, int(limit)), max(0, int(offset))])

        return self.fetch_all(query, params)

    def count_filtered_segments(
        self,
        audio_file_id=None,
        search=None,
        speaker_id=None,
        speaker_type=None,
        alignment_status=None,
    ):

        where, params = self._build_segment_filters(
            audio_file_id=audio_file_id,
            search=search,
            speaker_id=speaker_id,
            speaker_type=speaker_type,
            alignment_status=alignment_status,
        )

        result = self.fetch_one(f"""
            SELECT COUNT(*) AS total
            FROM transcript_segments ts
            JOIN audio_files af
                ON af.id = ts.audio_file_id
            WHERE {where}
        """, params)

        return result["total"]

    def get_segment(self, segment_id):
        return self.fetch_one("""
            SELECT
                ts.*,
                af.source_file
            FROM transcript_segments ts
            JOIN audio_files af
                ON af.id = ts.audio_file_id
            WHERE ts.id = ?
        """, (segment_id,))

    def get_words(
        self,
        segment_id,
        speaker_id=None,
        speaker_type=None,
        alignment_status=None,
    ):

        conditions = ["segment_id = ?"]
        params = [segment_id]

        if speaker_id:
            if speaker_type == "local":
                conditions.append("local_speaker_id = ?")
            elif speaker_type == "global":
                conditions.append("global_speaker_id = ?")
            else:
                raise ValueError("Invalid speaker_type")

            params.append(speaker_id)

        if alignment_status:
            conditions.append("alignment_status = ?")
            params.append(alignment_status)

        where = " AND ".join(conditions)

        return self.fetch_all(f"""
            SELECT *
            FROM transcript_words
            WHERE {where}
            ORDER BY word_index
        """, params)

    def list_speaker_options(self):
        return self.fetch_all("""
            SELECT
                'local' AS speaker_type,
                local_speaker_id AS speaker_id,
                COUNT(*) AS word_count
            FROM transcript_words
            WHERE local_speaker_id IS NOT NULL
            GROUP BY local_speaker_id

            UNION ALL

            SELECT
                'global' AS speaker_type,
                global_speaker_id AS speaker_id,
                COUNT(*) AS word_count
            FROM transcript_words
            WHERE global_speaker_id IS NOT NULL
            GROUP BY global_speaker_id

            ORDER BY speaker_type, speaker_id
        """)

    def count_words(self):
        return self.conn.execute(
            "SELECT COUNT(*) FROM transcript_words"
        ).fetchone()[0]

    def count_segments(self):
        return self.conn.execute(
            "SELECT COUNT(*) FROM transcript_segments"
        ).fetchone()[0]

    def get_alignment_summary(self):
        totals = self.fetch_one("""
            SELECT
                COUNT(*) AS total_words,
                SUM(
                    CASE WHEN global_speaker_id IS NOT NULL
                    THEN 1 ELSE 0 END
                ) AS attributed_words
            FROM transcript_words
        """)

        statuses = self.fetch_all("""
            SELECT
                alignment_status,
                COUNT(*) AS word_count
            FROM transcript_words
            GROUP BY alignment_status
            ORDER BY word_count DESC
        """)

        total = totals["total_words"] or 0
        attributed = totals["attributed_words"] or 0

        return {
            "total_words": total,
            "attributed_words": attributed,
            "unassigned_words": total - attributed,
            "assignment_rate": round(
                attributed / total * 100, 2
            ) if total else 0,
            "statuses": statuses,
        }
