from .base import BaseRepository


class AudioRepository(BaseRepository):

    def list_files(
        self,
        search=None,
        language=None,
        order_by="source_file",
        descending=False,
        limit=None,
        offset=0
    ):

        allowed_order = {
            "source_file": "af.source_file",
            "duration": "af.duration_seconds",
            "words": "af.asr_word_count",
            "speakers": "af.speaker_count",
        }

        order = allowed_order.get(order_by)

        if order is None:
            raise ValueError("Invalid order_by")

        conditions = []
        params = []

        if search:
            conditions.append(
                "(af.source_file LIKE ? OR "
                "af.standardized_file LIKE ?)"
            )
            params.extend([f"%{search}%"] * 2)

        if language:
            conditions.append("af.language = ?")
            params.append(language)

        where = (
            "WHERE " + " AND ".join(conditions)
            if conditions else ""
        )

        direction = "DESC" if descending else "ASC"

        query = f'''
            SELECT
                af.*,
                COUNT(DISTINCT ls.local_speaker_id)
                    AS local_speaker_count
            FROM audio_files af
            LEFT JOIN local_speakers ls
                ON ls.audio_file_id = af.id
            {where}
            GROUP BY af.id
            ORDER BY {order} {direction}
        '''

        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([int(limit), int(offset)])

        return self.fetch_all(query, params)

    def get_file(self, source_file):
        return self.fetch_one(
            '''
            SELECT *
            FROM audio_files
            WHERE source_file = ?
            ''',
            (source_file,)
        )

    def get_file_by_id(self, audio_file_id):
        return self.fetch_one(
            '''
            SELECT *
            FROM audio_files
            WHERE id = ?
            ''',
            (audio_file_id,)
        )


    def list_file_speakers(self, audio_file_id):

        return self.fetch_all(
            """
            SELECT
                ls.local_speaker_id,
                ls.speaker_label,
                sm.global_speaker_id,
                sm.embedding_count,
                sm.speech_seconds,
                COUNT(tw.id) AS total_words
            FROM local_speakers ls
            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = ls.local_speaker_id
                AND sm.audio_file_id = ls.audio_file_id
            LEFT JOIN transcript_segments ts
                ON ts.audio_file_id = ls.audio_file_id
            LEFT JOIN transcript_words tw
                ON tw.segment_id = ts.id
                AND tw.local_speaker_id = ls.local_speaker_id
            WHERE ls.audio_file_id = ?
            GROUP BY
                ls.local_speaker_id,
                ls.speaker_label,
                sm.global_speaker_id,
                sm.embedding_count,
                sm.speech_seconds
            ORDER BY total_words DESC
            """,
            (audio_file_id,)
        )

    def get_summary(self):
        summary = self.fetch_one('''
            SELECT
                COUNT(*) AS total_files,
                ROUND(SUM(duration_seconds), 2)
                    AS total_duration_seconds,
                SUM(asr_word_count) AS total_words,
                SUM(speaker_count) AS total_local_speaker_count
            FROM audio_files
        ''')

        languages = self.fetch_all('''
            SELECT language, COUNT(*) AS file_count
            FROM audio_files
            GROUP BY language
            ORDER BY file_count DESC
        ''')

        summary["languages"] = languages

        return summary
