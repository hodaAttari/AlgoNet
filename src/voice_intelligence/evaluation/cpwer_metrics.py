
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import jiwer

from scipy.optimize import linear_sum_assignment

from text_normalizer import normalize_text


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/database/algonet_phase6.db"
GOLD_DIR = ROOT / "data/gold/annotations"
OUTPUT_DIR = ROOT / "reports/evaluation"

manifest = pd.read_csv(
    GOLD_DIR / "gold_manifest.csv"
)

gold_turns = pd.read_csv(
    GOLD_DIR / "gold_turns.csv"
)


def edit_cost(reference, hypothesis):

    result = jiwer.process_words(
        reference, hypothesis
    )

    return (
        result.substitutions
        + result.deletions
        + result.insertions
    )


def calculate_cpwer(reference, hypothesis):

    ref_ids = list(reference)
    hyp_ids = list(hypothesis)

    size = max(len(ref_ids), len(hyp_ids))

    if size == 0:
        return None, []

    costs = np.zeros(
        (size, size), dtype=int
    )

    for i in range(size):

        ref_text = (
            reference[ref_ids[i]]
            if i < len(ref_ids)
            else ""
        )

        for j in range(size):

            hyp_text = (
                hypothesis[hyp_ids[j]]
                if j < len(hyp_ids)
                else ""
            )

            costs[i, j] = edit_cost(
                ref_text, hyp_text
            )

    row_indices, col_indices = (
        linear_sum_assignment(costs)
    )

    total_errors = int(
        costs[row_indices, col_indices].sum()
    )

    reference_words = sum(
        len(text.split())
        for text in reference.values()
    )

    mappings = []

    for i, j in zip(
        row_indices, col_indices
    ):

        mappings.append({
            "reference": (
                ref_ids[i]
                if i < len(ref_ids)
                else None
            ),
            "hypothesis": (
                hyp_ids[j]
                if j < len(hyp_ids)
                else None
            ),
            "errors": int(costs[i, j])
        })

    score = (
        total_errors / reference_words
        if reference_words > 0
        else None
    )

    return score, mappings


results = []

with sqlite3.connect(
    f"{DB_PATH.as_uri()}?mode=ro", uri=True
) as conn:

    for clip in manifest.itertuples(index=False):

        gold = gold_turns[
            gold_turns["clip_id"] == clip.clip_id
        ].sort_values("start_seconds")

        if gold.empty:
            continue

        if gold["transcript"].fillna("").str.contains(
            "[UNINTELLIGIBLE]",
            regex=False,
            case=False
        ).any():
            continue

        reference = {
            speaker: normalize_text(
                " ".join(
                    rows["transcript"]
                    .fillna("")
                    .astype(str)
                )
            )
            for speaker, rows in gold.groupby(
                "gold_speaker_id"
            )
        }

        words = pd.read_sql_query(
            """
            SELECT
                w.word,
                w.local_speaker_id,
                w.global_speaker_id,
                w.start_seconds
            FROM transcript_words w
            JOIN transcript_segments s
                ON s.id = w.segment_id
            JOIN audio_files a
                ON a.id = s.audio_file_id
            WHERE a.source_file = ?
              AND (
                  w.start_seconds + w.end_seconds
              ) / 2 >= ?
              AND (
                  w.start_seconds + w.end_seconds
              ) / 2 < ?
            ORDER BY
                w.start_seconds,
                s.segment_index,
                w.word_index
            """,
            conn,
            params=(
                clip.source_file,
                clip.start_seconds,
                clip.end_seconds
            )
        )

        for speaker_column in [
            "local_speaker_id",
            "global_speaker_id"
        ]:

            assigned = words[
                words[speaker_column].notna()
            ]

            unassigned = words[
                words[speaker_column].isna()
            ]

            hypothesis = {
                speaker: normalize_text(
                    " ".join(
                        rows["word"]
                        .fillna("")
                        .astype(str)
                    )
                )
                for speaker, rows in assigned.groupby(
                    speaker_column
                )
            }

            score, mappings = calculate_cpwer(
                reference, hypothesis
            )

            ref_word_count = sum(
                len(text.split())
                for text in reference.values()
            )

            unassigned_word_count = len(
                normalize_text(
                    " ".join(
                        unassigned["word"]
                        .fillna("")
                        .astype(str)
                    )
                ).split()
            )

            # Strict attribution penalty:
            # unassigned words cannot match a speaker.
            penalty = (
                unassigned_word_count / ref_word_count
                if ref_word_count
                else None
            )

            strict_score = (
                score + penalty
                if score is not None
                and penalty is not None
                else None
            )

            result = {
                "clip_id": clip.clip_id,
                "speaker_level": speaker_column,
                "reference_speakers": len(reference),
                "predicted_speakers": len(hypothesis),
                "unassigned_words": unassigned_word_count,
                "cpWER_assigned_only": score,
                "attribution_penalized_cpWER": strict_score
            }

            results.append(result)

            print("\nRESULT:", result)

            print("\nOPTIMAL TEXT MAPPING")

            for mapping in mappings:
                print(mapping)

pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "pilot_cpwer_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved pilot_cpwer_metrics.csv")
