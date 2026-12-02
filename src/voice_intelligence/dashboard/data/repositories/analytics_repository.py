import csv
import json

from pathlib import Path

from ...config import ANALYTICS_DIR


class AnalyticsRepository:

    JSON_FILES = {
        "speaker": "speaker_analytics.json",
        "cross_file": "cross_file_analytics.json",
        "temporal": "temporal_analytics.json",
    }

    CSV_FILES = {
        "global_speakers": "global_speaker_analytics.csv",
        "local_speakers": "local_speaker_analytics.csv",
        "speaker_transitions": "speaker_transitions.csv",
        "speaker_activity": "speaker_activity_timeline.csv",
        "file_activity": "file_activity_timeline.csv",
        "shared_file_pairs": "shared_speaker_file_pairs.csv",
    }

    def __init__(self, directory=None):
        self.directory = Path(directory or ANALYTICS_DIR)

    def load_json(self, name):

        if name not in self.JSON_FILES:
            raise ValueError(f"Unknown analytics dataset: {name}")

        path = self.directory / self.JSON_FILES[name]

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(encoding="utf-8") as f:
            return json.load(f)

    def load_csv(self, name):

        if name not in self.CSV_FILES:
            raise ValueError(f"Unknown CSV dataset: {name}")

        path = self.directory / self.CSV_FILES[name]

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as f:
            return list(csv.DictReader(f))

    def available_datasets(self):
        return {
            "json": list(self.JSON_FILES),
            "csv": list(self.CSV_FILES),
        }
