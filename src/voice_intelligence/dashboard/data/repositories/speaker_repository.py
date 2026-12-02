from .base import BaseRepository


class SpeakerRepository(BaseRepository):

    def list_global_speakers(self, search=None):

        query = '''
            WITH membership_stats AS (
                SELECT
                    sm.global_speaker_id,
                    COUNT(*) AS local_speaker_count,
                    COUNT(DISTINCT af.source_file)
                        AS file_count,
                    SUM(sm.speech_seconds)
                        AS mapping_speech_seconds
                FROM speaker_memberships sm
                JOIN audio_files af
                    ON af.id = sm.audio_file_id
                GROUP BY sm.global_speaker_id
            ),

            word_stats AS (
                SELECT
                    global_speaker_id,
                    COUNT(*) AS total_words,
                    AVG(probability) AS avg_confidence
                FROM transcript_words
                WHERE global_speaker_id IS NOT NULL
                GROUP BY global_speaker_id
            )

            SELECT
                s.*,
                COALESCE(m.local_speaker_count, 0)
                    AS local_speaker_count,
                COALESCE(m.file_count, 0) AS file_count,
                COALESCE(m.mapping_speech_seconds, 0)
                    AS mapping_speech_seconds,
                COALESCE(w.total_words, 0) AS total_words,
                w.avg_confidence

            FROM speakers s

            LEFT JOIN membership_stats m
                ON m.global_speaker_id = s.global_speaker_id

            LEFT JOIN word_stats w
                ON w.global_speaker_id = s.global_speaker_id
        '''

        params = ()

        if search:
            query += " WHERE s.global_speaker_id LIKE ?"
            params = (f"%{search}%",)

        query += " ORDER BY s.global_speaker_id"

        return self.fetch_all(query, params)

    def get_global_speaker(self, speaker_id):
        return self.fetch_one(
            '''
            SELECT *
            FROM speakers
            WHERE global_speaker_id = ?
            ''',
            (speaker_id,)
        )

    def get_memberships(self, speaker_id):
        return self.fetch_all(
            '''
            SELECT
                sm.*,
                af.source_file,
                af.duration_seconds,
                af.language
            FROM speaker_memberships sm
            JOIN audio_files af
                ON af.id = sm.audio_file_id
            WHERE sm.global_speaker_id = ?
            ORDER BY af.source_file
            ''',
            (speaker_id,)
        )

    def list_local_speakers(self, include_unmapped=True):

        query = '''
            WITH turn_stats AS (
                SELECT
                    local_speaker_id,
                    SUM(CASE WHEN turn_type = 'regular'
                        THEN 1 ELSE 0 END) AS regular_turns,
                    SUM(CASE WHEN turn_type = 'exclusive'
                        THEN 1 ELSE 0 END) AS exclusive_turns
                FROM diarization_turns
                GROUP BY local_speaker_id
            )

            SELECT
                ls.local_speaker_id,
                ls.speaker_label,
                af.source_file,
                sm.global_speaker_id,
                COALESCE(ts.regular_turns, 0)
                    AS regular_turn_count,
                COALESCE(ts.exclusive_turns, 0)
                    AS exclusive_turn_count

            FROM local_speakers ls

            JOIN audio_files af
                ON af.id = ls.audio_file_id

            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = ls.local_speaker_id

            LEFT JOIN turn_stats ts
                ON ts.local_speaker_id = ls.local_speaker_id
        '''

        if not include_unmapped:
            query += " WHERE sm.global_speaker_id IS NOT NULL"

        query += " ORDER BY af.source_file, ls.local_speaker_id"

        return self.fetch_all(query)

    def get_unmapped_local_speakers(self):
        return self.fetch_all('''
            SELECT
                ls.*,
                af.source_file
            FROM local_speakers ls
            JOIN audio_files af
                ON af.id = ls.audio_file_id
            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = ls.local_speaker_id
            WHERE sm.local_speaker_id IS NULL
            ORDER BY af.source_file
        ''')
