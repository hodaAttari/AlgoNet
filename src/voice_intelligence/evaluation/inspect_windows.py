
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DB_PATH = ROOT / "data/database/algonet_phase6.db"
OUTPUT_DIR = ROOT / "reports/evaluation/baseline"

BIN_SECONDS = 60


def inspect_windows():
    conn = sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro",
        uri=True
    )

    try:
        query = """
        SELECT
            a.source_file,
            a.duration_seconds,
            w.start_seconds,
            w.end_seconds,
            w.probability,
            w.alignment_status,
            w.global_speaker_id

        FROM transcript_words w
        JOIN transcript_segments s
            ON w.segment_id = s.id
        JOIN audio_files a
            ON s.audio_file_id = a.id
        """

        words = pd.read_sql_query(query, conn)

    finally:
        conn.close()

    words["bin_id"] = (
        words["start_seconds"] // BIN_SECONDS
    ).astype(int)

    words["assigned"] = (
        words["global_speaker_id"].notna()
    ).astype(int)

    words["no_overlap"] = (
        words["alignment_status"] == "no_overlap"
    ).astype(int)

    words["ambiguous"] = (
        words["alignment_status"] == "ambiguous"
    ).astype(int)

    words["zero_duration"] = (
        words["start_seconds"] == words["end_seconds"]
    ).astype(int)

    windows = (
        words.groupby(["source_file", "bin_id"])
        .agg(
            duration_seconds=("duration_seconds", "first"),
            word_count=("start_seconds", "size"),
            avg_confidence=("probability", "mean"),
            assigned_words=("assigned", "sum"),
            no_overlap_words=("no_overlap", "sum"),
            ambiguous_words=("ambiguous", "sum"),
            zero_duration_words=("zero_duration", "sum"),
            speaker_count=("global_speaker_id", "nunique")
        )
        .reset_index()
    )

    windows["start_seconds"] = (
        windows["bin_id"] * BIN_SECONDS
    )

    windows["end_seconds"] = (
        windows["start_seconds"] + BIN_SECONDS
    ).clip(upper=windows["duration_seconds"])

    windows["assignment_rate"] = (
        windows["assigned_words"]
        / windows["word_count"]
    )

    windows["unassigned_rate"] = (
        1 - windows["assignment_rate"]
    )

    windows["ambiguity_rate"] = (
        windows["ambiguous_words"]
        / windows["word_count"]
    )

    windows["zero_duration_rate"] = (
        windows["zero_duration_words"]
        / windows["word_count"]
    )

    windows["difficulty_score"] = (
        0.4 * (1 - windows["avg_confidence"])
        + 0.4 * windows["unassigned_rate"]
        + 0.1 * windows["ambiguity_rate"]
        + 0.1 * windows["zero_duration_rate"]
    )

    windows = windows.sort_values(
        "difficulty_score",
        ascending=False
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    windows.to_csv(
        OUTPUT_DIR / "baseline_window_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nTOTAL WINDOWS WITH WORDS:", len(windows))

    print("\nTOP 20 DIFFICULT WINDOWS\n")

    columns = [
        "source_file",
        "start_seconds",
        "end_seconds",
        "word_count",
        "avg_confidence",
        "assignment_rate",
        "speaker_count",
        "difficulty_score"
    ]

    eligible = windows[windows["word_count"] >= 20]

    print(
        eligible[columns]
        .head(20)
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved to:")
    print(OUTPUT_DIR / "baseline_window_statistics.csv")


if __name__ == "__main__":
    inspect_windows()
