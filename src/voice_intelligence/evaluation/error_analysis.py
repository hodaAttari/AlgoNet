
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DB_PATH = ROOT / "data/database/algonet_phase6.db"
GOLD_DIR = ROOT / "data/gold/annotations"
OUTPUT_DIR = ROOT / "reports/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(GOLD_DIR / "gold_manifest.csv")
gold_turns = pd.read_csv(GOLD_DIR / "gold_turns.csv")

results = []

with sqlite3.connect(
    f"{DB_PATH.as_uri()}?mode=ro", uri=True
) as conn:

    for clip in manifest.itertuples(index=False):

        reference = gold_turns[
            gold_turns["clip_id"] == clip.clip_id
        ]

        if reference.empty:
            continue

        predicted = pd.read_sql_query(
            """
            SELECT
                d.start_seconds,
                d.end_seconds,
                d.local_speaker_id
            FROM diarization_turns d
            JOIN audio_files a
                ON a.id = d.audio_file_id
            WHERE a.source_file = ?
              AND d.turn_type = 'regular'
              AND d.start_seconds < ?
              AND d.end_seconds > ?
            """,
            conn,
            params=(
                clip.source_file,
                clip.end_seconds,
                clip.start_seconds
            )
        )

        asr = pd.read_sql_query(
            """
            SELECT
                s.start_seconds,
                s.end_seconds,
                s.text
            FROM transcript_segments s
            JOIN audio_files a
                ON a.id = s.audio_file_id
            WHERE a.source_file = ?
              AND s.start_seconds < ?
              AND s.end_seconds > ?
            """,
            conn,
            params=(
                clip.source_file,
                clip.end_seconds,
                clip.start_seconds
            )
        )

        start = float(clip.start_seconds)
        end = float(clip.end_seconds)

        boundaries = {start, end}

        for df in [reference, predicted, asr]:

            for row in df.itertuples(index=False):

                boundaries.add(
                    max(start, float(row.start_seconds))
                )

                boundaries.add(
                    min(end, float(row.end_seconds))
                )

        boundaries = sorted(
            t for t in boundaries
            if start <= t <= end
        )

        for left, right in zip(
            boundaries, boundaries[1:]
        ):

            ref_count = reference[
                (reference["start_seconds"] < right)
                & (reference["end_seconds"] > left)
            ]["gold_speaker_id"].nunique()

            pred_count = predicted[
                (predicted["start_seconds"] < right)
                & (predicted["end_seconds"] > left)
            ]["local_speaker_id"].nunique()

            asr_active = (
                (asr["start_seconds"] < right)
                & (asr["end_seconds"] > left)
            ).any()

            duration = right - left

            results.append({
                "clip_id": clip.clip_id,
                "source_file": clip.source_file,
                "start_seconds": left,
                "end_seconds": right,
                "relative_start": left - start,
                "relative_end": right - start,
                "duration_seconds": duration,
                "reference_speakers": ref_count,
                "predicted_speakers": pred_count,
                "asr_active": bool(asr_active),
                "diarization_missing": (
                    ref_count > 0 and pred_count == 0
                ),
                "speaker_count_deficit": (
                    ref_count > pred_count
                ),
                "asr_missing": (
                    ref_count > 0 and not asr_active
                ),
                "both_missing": (
                    ref_count > 0
                    and pred_count == 0
                    and not asr_active
                )
            })

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_DIR / "error_timeline.csv",
    index=False,
    encoding="utf-8-sig"
)

if not df.empty:

    print("\nERROR ANALYSIS SUMMARY")

    for column in [
        "diarization_missing",
        "speaker_count_deficit",
        "asr_missing",
        "both_missing"
    ]:

        duration = df.loc[
            df[column], "duration_seconds"
        ].sum()

        print(f"{column}: {duration:.3f} seconds")

    print("\nINTERVALS WHERE BOTH SYSTEMS MISS SPEECH")

    print(
        df[df["both_missing"]][[
            "source_file",
            "start_seconds",
            "end_seconds",
            "reference_speakers"
        ]].round(3).to_string(index=False)
    )

print("\nSaved error_timeline.csv")
