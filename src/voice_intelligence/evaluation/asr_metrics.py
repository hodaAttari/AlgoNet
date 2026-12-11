
import sqlite3
from pathlib import Path

import pandas as pd
import jiwer

from text_normalizer import normalize_text


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/database/algonet_phase6.db"

GOLD_DIR = ROOT / "data/gold/annotations"

OUTPUT_DIR = ROOT / "reports/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    GOLD_DIR / "gold_manifest.csv"
)

turns = pd.read_csv(
    GOLD_DIR / "gold_turns.csv"
)

results = []

conn = sqlite3.connect(
    f"{DB_PATH.as_uri()}?mode=ro",
    uri=True
)

try:

    for _, clip in manifest.iterrows():

        clip_id = clip["clip_id"]

        start = float(clip["start_seconds"])
        end = float(clip["end_seconds"])

        gold = turns[
            turns["clip_id"] == clip_id
        ].sort_values(
            ["start_seconds", "end_seconds"],
            kind="stable"
        )

        raw_reference = " ".join(
            gold["transcript"]
            .fillna("")
            .astype(str)
        )

        if "[UNINTELLIGIBLE]" in raw_reference.upper():
            print(
                f"Skipping {clip_id}: "
                "contains unintelligible speech."
            )
            continue

        words = pd.read_sql_query(
            """
            SELECT
                w.word,
                w.start_seconds,
                w.end_seconds
            FROM transcript_words w
            JOIN transcript_segments s
                ON s.id = w.segment_id
            JOIN audio_files a
                ON a.id = s.audio_file_id
            WHERE a.source_file = ?
              AND (
                  (w.start_seconds + w.end_seconds) / 2
              ) >= ?
              AND (
                  (w.start_seconds + w.end_seconds) / 2
              ) < ?
            ORDER BY
                w.start_seconds,
                s.segment_index,
                w.word_index
            """,
            conn,
            params=(
                clip["source_file"],
                start,
                end
            )
        )

        raw_hypothesis = " ".join(
            words["word"]
            .fillna("")
            .astype(str)
        )

        reference = normalize_text(
            raw_reference
        )

        hypothesis = normalize_text(
            raw_hypothesis
        )

        if not reference:
            print(
                f"Skipping {clip_id}: "
                "empty reference."
            )
            continue

        word_result = jiwer.process_words(
            reference,
            hypothesis
        )

        char_result = jiwer.process_characters(
            reference,
            hypothesis
        )

        result = {
            "clip_id": clip_id,
            "source_file": clip["source_file"],
            "split": clip["split"],
            "reference_words": len(reference.split()),
            "hypothesis_words": len(hypothesis.split()),
            "substitutions": word_result.substitutions,
            "deletions": word_result.deletions,
            "insertions": word_result.insertions,
            "WER": word_result.wer,
            "CER": char_result.cer,
            "evaluation_status": "pilot_diagnostic"
        }

        results.append(result)

        print("\n" + "=" * 50)
        print("CLIP:", clip_id)

        print("\nREFERENCE:")
        print(reference)

        print("\nHYPOTHESIS:")
        print(hypothesis)

        print("\nRESULTS:")

        for key, value in result.items():
            print(f"{key}: {value}")

        print("\nWORD ALIGNMENT:")
        print(
            jiwer.visualize_alignment(
                word_result
            )
        )

finally:
    conn.close()

if results:
    output_path = (
        OUTPUT_DIR
        / "pilot_asr_metrics.csv"
    )

    pd.DataFrame(results).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved:", output_path)
else:
    print("No eligible clips were evaluated.")
