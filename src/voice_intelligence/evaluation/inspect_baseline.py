
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DB_PATH = ROOT / "data/database/algonet_phase6.db"
OUTPUT_DIR = ROOT / "reports/evaluation/baseline"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_baseline():
    conn = sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro",
        uri=True
    )

    try:
        query = """
        SELECT
            a.id AS audio_id,
            a.source_file,
            ROUND(a.duration_seconds, 2) AS duration_seconds,
            a.language,
            ROUND(a.language_probability, 4)
                AS language_probability,
            a.speaker_count,
            COUNT(w.id) AS word_count,
            SUM(
                CASE WHEN w.global_speaker_id IS NOT NULL
                THEN 1 ELSE 0 END
            ) AS assigned_words,
            SUM(
                CASE WHEN w.alignment_status = 'no_overlap'
                THEN 1 ELSE 0 END
            ) AS no_overlap_words,
            SUM(
                CASE WHEN w.alignment_status = 'ambiguous'
                THEN 1 ELSE 0 END
            ) AS ambiguous_words,
            SUM(
                CASE WHEN w.start_seconds = w.end_seconds
                THEN 1 ELSE 0 END
            ) AS zero_duration_words,
            ROUND(AVG(w.probability), 4)
                AS avg_asr_confidence

        FROM audio_files a
        LEFT JOIN transcript_segments s
            ON s.audio_file_id = a.id
        LEFT JOIN transcript_words w
            ON w.segment_id = s.id

        GROUP BY a.id
        ORDER BY a.id
        """

        df = pd.read_sql_query(query, conn)

        df["assignment_rate"] = (
            df["assigned_words"]
            / df["word_count"].replace(0, float("nan"))
            * 100
        ).round(2)

        df["duration_minutes"] = (
            df["duration_seconds"] / 60
        ).round(2)

        df.to_csv(
            OUTPUT_DIR / "baseline_file_statistics.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print("\nBASELINE FILE STATISTICS\n")
        print(df.to_string(index=False))

        print("\nSUMMARY")
        print("Files:", len(df))
        print("Words:", df["word_count"].sum())
        print("Assigned:", df["assigned_words"].sum())
        print("No overlap:", df["no_overlap_words"].sum())
        print("Ambiguous:", df["ambiguous_words"].sum())
        print("Zero duration:", df["zero_duration_words"].sum())

        print("\nSaved to:")
        print(OUTPUT_DIR / "baseline_file_statistics.csv")

    finally:
        conn.close()


if __name__ == "__main__":
    inspect_baseline()
