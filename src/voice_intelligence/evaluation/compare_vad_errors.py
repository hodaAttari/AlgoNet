
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/evaluation"

errors = pd.read_csv(
    REPORT / "error_timeline.csv"
)

vad = pd.read_csv(
    REPORT / "vad_error_timeline.csv"
)

results = []

for clip_id, group in errors.groupby("clip_id"):

    both_missing = group[
        group["both_missing"] == True
    ]

    vad_missing = vad[
        (vad["clip_id"] == clip_id)
        & (vad["status"] == "FN")
    ]

    shared_error = 0.0

    for a in both_missing.itertuples():

        for b in vad_missing.itertuples():

            shared_error += max(
                0,
                min(a.end_seconds, b.end_seconds)
                - max(a.start_seconds, b.start_seconds)
            )

    total = both_missing[
        "duration_seconds"
    ].sum()

    result = {
        "clip_id": clip_id,
        "asr_diarization_missing": total,
        "vad_also_missing": shared_error,
        "vad_detected_but_others_missing":
            max(0, total - shared_error),
        "shared_error_ratio":
            shared_error / total if total else None
    }

    results.append(result)

    print("\n", result)

pd.DataFrame(results).to_csv(
    REPORT / "shared_pipeline_errors.csv",
    index=False,
    encoding="utf-8-sig"
)
