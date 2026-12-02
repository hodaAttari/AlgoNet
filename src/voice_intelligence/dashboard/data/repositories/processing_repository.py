from .base import BaseRepository


class ProcessingRepository(BaseRepository):

    def list_runs(self):
        return self.fetch_all('''
            SELECT *
            FROM processing_runs
            ORDER BY id
        ''')

    def get_run_by_stage(self, stage):
        return self.fetch_one(
            '''
            SELECT *
            FROM processing_runs
            WHERE stage = ?
            ORDER BY id DESC
            LIMIT 1
            ''',
            (stage,)
        )
