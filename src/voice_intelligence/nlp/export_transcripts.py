
import json
import sqlite3

from pathlib import Path

import pandas as pd

from persian_normalizer import (
    normalize_persian,
    normalize_for_search
)


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/database/algonet_phase6.db"

OUTPUT = ROOT / "data/nlp"
REPORT = ROOT / "reports/nlp"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)


with sqlite3.connect(
    f"{DB_PATH.as_uri()}?mode=ro",
    uri=True
) as conn:

    segments = pd.read_sql_query("""
        SELECT
            s.id AS segment_id,
            a.id AS audio_file_id,
            a.source_file,
            a.language,
            a.language_probability,
            s.segment_index,
            s.start_seconds,
            s.end_seconds,
            s.text AS raw_text
        FROM transcript_segments s
        JOIN audio_files a
            ON a.id = s.audio_file_id
        ORDER BY
            a.id,
            s.start_seconds,
            s.segment_index
    """, conn)

    words = pd.read_sql_query("""
        SELECT
            w.id AS word_id,
            w.segment_id,
            a.id AS audio_file_id,
            a.source_file,
            w.word_index,
            w.word AS raw_word,
            w.start_seconds,
            w.end_seconds,
            w.probability,
            w.local_speaker_id,
            w.global_speaker_id,
            w.alignment_status,
            w.alignment_score
        FROM transcript_words w
        JOIN transcript_segments s
            ON s.id = w.segment_id
        JOIN audio_files a
            ON a.id = s.audio_file_id
        ORDER BY
            a.id,
            s.segment_index,
            w.word_index
    """, conn)


segments["raw_text"] = (
    segments["raw_text"].fillna("")
)

segments["normalized_text"] = (
    segments["raw_text"]
    .map(normalize_persian)
)

segments["search_text"] = (
    segments["raw_text"]
    .map(normalize_for_search)
)

segments["normalized_word_count"] = (
    segments["search_text"]
    .str.split()
    .str.len()
)

segments["duration_seconds"] = (
    segments["end_seconds"]
    - segments["start_seconds"]
)

words["raw_word"] = (
    words["raw_word"].fillna("")
)

words["normalized_word"] = (
    words["raw_word"]
    .map(normalize_persian)
)

words["search_word"] = (
    words["raw_word"]
    .map(normalize_for_search)
)

words["speaker_assigned"] = (
    words["local_speaker_id"]
    .fillna("")
    .str.strip()
    .ne("")
)


segments.to_csv(
    OUTPUT / "normalized_segments.csv",
    index=False,
    encoding="utf-8-sig"
)

words.to_csv(
    OUTPUT / "normalized_words.csv",
    index=False,
    encoding="utf-8-sig"
)


summary = {
    "total_files": int(
        segments["source_file"].nunique()
    ),
    "total_segments": int(len(segments)),
    "total_words": int(len(words)),
    "changed_segments": int(
        (
            segments["raw_text"]
            != segments["normalized_text"]
        ).sum()
    ),
    "empty_normalized_segments": int(
        segments["normalized_text"].eq("").sum()
    ),
    "assigned_words": int(
        words["speaker_assigned"].sum()
    ),
    "unassigned_words": int(
        (~words["speaker_assigned"]).sum()
    ),
    "mean_asr_probability": float(
        words["probability"].mean()
    )
}

(REPORT / "transcript_export_summary.json").write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))

print("\nTranscript export completed.")
