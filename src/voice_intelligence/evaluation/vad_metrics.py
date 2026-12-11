
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

GOLD_DIR = ROOT / "data/gold/annotations"
REPORT_DIR = ROOT / "reports/evaluation"

manifest = pd.read_csv(
    GOLD_DIR / "gold_manifest.csv"
)

turns = pd.read_csv(
    GOLD_DIR / "gold_turns.csv"
)

with open(
    ROOT / "reports/vad/vad_manifest.json",
    encoding="utf-8"
) as f:
    vad_data = json.load(f)

vad_records = {
    row["source_file"]: row
    for row in vad_data["records"]
    if row["status"] == "success"
}


def divide(a, b):
    return a / b if b else None


results = []
timeline_rows = []

for clip in manifest.itertuples(index=False):

    if clip.source_file not in vad_records:
        print("Missing VAD:", clip.source_file)
        continue

    start = float(clip.start_seconds)
    end = float(clip.end_seconds)

    gold = turns[
        turns["clip_id"] == clip.clip_id
    ]

    ref_intervals = [
        (max(start, row.start_seconds),
         min(end, row.end_seconds))
        for row in gold.itertuples(index=False)
    ]

    pred_intervals = [
        (max(start, row["start_seconds"]),
         min(end, row["end_seconds"]))
        for row in vad_records[
            clip.source_file
        ]["speech_segments"]
    ]

    ref_intervals = [
        (s, e) for s, e in ref_intervals if s < e
    ]

    pred_intervals = [
        (s, e) for s, e in pred_intervals if s < e
    ]

    boundaries = sorted(
        {start, end}
        | {
            t
            for interval in ref_intervals + pred_intervals
            for t in interval
        }
    )

    tp = fp = fn = tn = 0.0

    for left, right in zip(
        boundaries, boundaries[1:]
    ):

        midpoint = (left + right) / 2
        duration = right - left

        ref_active = any(
            s <= midpoint < e
            for s, e in ref_intervals
        )

        vad_active = any(
            s <= midpoint < e
            for s, e in pred_intervals
        )

        if ref_active and vad_active:
            tp += duration
            status = "TP"

        elif ref_active and not vad_active:
            fn += duration
            status = "FN"

        elif not ref_active and vad_active:
            fp += duration
            status = "FP"

        else:
            tn += duration
            status = "TN"

        timeline_rows.append({
            "clip_id": clip.clip_id,
            "start_seconds": left,
            "end_seconds": right,
            "duration_seconds": duration,
            "status": status
        })

    result = {
        "clip_id": clip.clip_id,
        "source_file": clip.source_file,
        "split": clip.split,
        "TP_seconds": tp,
        "FP_seconds": fp,
        "FN_seconds": fn,
        "TN_seconds": tn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "miss_rate": divide(fn, tp + fn),
        "false_alarm_rate": divide(fp, fp + tn),
        "accuracy": divide(
            tp + tn, tp + tn + fp + fn
        )
    }

    results.append(result)

    print("\nVAD RESULTS")

    for key, value in result.items():
        print(key, ":", value)

    assert abs(
        tp + fp + fn + tn - (end - start)
    ) < 1e-6

REPORT_DIR.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    REPORT_DIR / "pilot_vad_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(timeline_rows).to_csv(
    REPORT_DIR / "vad_error_timeline.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nVAD reports saved.")
