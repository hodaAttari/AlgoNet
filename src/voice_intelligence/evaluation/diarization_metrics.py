
import sqlite3
from pathlib import Path

import pandas as pd

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import (
    DiarizationErrorRate,
    JaccardErrorRate,
)


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/database/algonet_phase6.db"
GOLD_DIR = ROOT / "data/gold/annotations"
OUTPUT_DIR = ROOT / "reports/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_annotation(
    rows, speaker_column, clip_start, clip_end
):
    annotation = Annotation()

    for index, row in enumerate(
        rows.itertuples(index=False)
    ):
        start = max(
            float(row.start_seconds), clip_start
        )

        end = min(
            float(row.end_seconds), clip_end
        )

        if start >= end:
            continue

        speaker = getattr(row, speaker_column)

        if pd.isna(speaker):
            continue

        annotation[
            Segment(start, end), index
        ] = str(speaker)

    return annotation


manifest = pd.read_csv(
    GOLD_DIR / "gold_manifest.csv"
)

gold_turns = pd.read_csv(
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

        source_file = clip["source_file"]

        start = float(clip["start_seconds"])
        end = float(clip["end_seconds"])

        reference_rows = gold_turns[
            gold_turns["clip_id"] == clip_id
        ]

        if reference_rows.empty:
            continue

        reference = build_annotation(
            reference_rows,
            "gold_speaker_id",
            start,
            end
        ).support()

        # Evaluate the entire selected clip,
        # including non-speech intervals.
        uem = Timeline([
            Segment(start, end)
        ])

        for turn_type in ["regular", "exclusive"]:

            hypothesis_rows = pd.read_sql_query(
                """
                SELECT
                    d.start_seconds,
                    d.end_seconds,
                    d.local_speaker_id
                FROM diarization_turns d
                JOIN audio_files a
                    ON a.id = d.audio_file_id

                WHERE a.source_file = ?
                  AND d.turn_type = ?
                  AND d.start_seconds < ?
                  AND d.end_seconds > ?

                ORDER BY d.start_seconds
                """,
                conn,
                params=(
                    source_file,
                    turn_type,
                    end,
                    start
                )
            )

            hypothesis = build_annotation(
                hypothesis_rows,
                "local_speaker_id",
                start,
                end
            ).support()

            for collar in [0.0, 0.25]:

                for skip_overlap in [False, True]:

                    der_metric = DiarizationErrorRate(
                        collar=collar,
                        skip_overlap=skip_overlap
                    )

                    jer_metric = JaccardErrorRate(
                        collar=collar,
                        skip_overlap=skip_overlap
                    )

                    details = der_metric(
                        reference,
                        hypothesis,
                        uem=uem,
                        detailed=True
                    )

                    jer = jer_metric(
                        reference,
                        hypothesis,
                        uem=uem
                    )

                    result = {
                        "clip_id": clip_id,
                        "source_file": source_file,
                        "split": clip["split"],
                        "turn_type": turn_type,
                        "collar": collar,
                        "skip_overlap": skip_overlap,
                        "reference_speakers": len(
                            reference.labels()
                        ),
                        "predicted_speakers": len(
                            hypothesis.labels()
                        ),
                        "reference_speech_seconds":
                            details["total"],
                        "missed_speech_seconds":
                            details["missed detection"],
                        "false_alarm_seconds":
                            details["false alarm"],
                        "speaker_confusion_seconds":
                            details["confusion"],
                        "DER":
                            details["diarization error rate"],
                        "JER": jer,
                        "evaluation_status":
                            "pilot_diagnostic"
                    }

                    results.append(result)

                    print("\n" + "=" * 45)

                    for key, value in result.items():
                        print(f"{key}: {value}")

finally:
    conn.close()


df = pd.DataFrame(results)

output_path = (
    OUTPUT_DIR / "pilot_diarization_metrics.csv"
)

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved:", output_path)

if not df.empty:

    columns = [
        "source_file",
        "turn_type",
        "collar",
        "skip_overlap",
        "DER",
        "JER"
    ]

    print("\nCOMPARISON TABLE\n")

    print(
        df[columns]
        .round(4)
        .to_string(index=False)
    )
