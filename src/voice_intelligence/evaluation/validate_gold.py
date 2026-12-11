
from pathlib import Path
from itertools import combinations

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
GOLD_DIR = ROOT / "data/gold/annotations"
OUTPUT_DIR = ROOT / "reports/evaluation"

manifest = pd.read_csv(
    GOLD_DIR / "gold_manifest.csv"
)

turns = pd.read_csv(
    GOLD_DIR / "gold_turns.csv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results = []

for _, clip in manifest.iterrows():

    clip_id = clip["clip_id"]

    group = turns[
        turns["clip_id"] == clip_id
    ].copy()

    group = group.sort_values("start_seconds")

    start = float(clip["start_seconds"])
    end = float(clip["end_seconds"])

    invalid = group[
        group["start_seconds"].isna()
        | group["end_seconds"].isna()
        | (group["start_seconds"] < start)
        | (group["end_seconds"] > end)
        | (
            group["start_seconds"]
            >= group["end_seconds"]
        )
    ]

    missing_speakers = group[
        group["gold_speaker_id"].isna()
        | group["gold_speaker_id"]
        .fillna("").str.strip().eq("")
    ]

    empty_text = group[
        group["transcript"]
        .fillna("").str.strip().eq("")
    ]

    duplicates = group.duplicated(
        subset=[
            "start_seconds",
            "end_seconds",
            "gold_speaker_id",
            "transcript"
        ]
    ).sum()

    valid = group.drop(
        index=invalid.index.union(
            missing_speakers.index
        )
    )

    actual_overlap = set()
    same_speaker_overlap = 0

    for (i, a), (j, b) in combinations(
        valid.iterrows(), 2
    ):
        overlap = (
            min(
                a["end_seconds"],
                b["end_seconds"]
            )
            - max(
                a["start_seconds"],
                b["start_seconds"]
            )
        )

        if overlap > 0:
            if (
                a["gold_speaker_id"]
                != b["gold_speaker_id"]
            ):
                actual_overlap.update([i, j])
            else:
                same_speaker_overlap += 1

    flagged = set(
        valid[
            valid["overlap"]
            .fillna(False)
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
        ].index
    )

    boundaries = sorted(
        {start, end}
        | set(valid["start_seconds"])
        | set(valid["end_seconds"])
    )

    speech_seconds = 0.0
    overlap_seconds = 0.0

    for a, b in zip(
        boundaries, boundaries[1:]
    ):
        active = valid[
            (valid["start_seconds"] < b)
            & (valid["end_seconds"] > a)
        ]["gold_speaker_id"].nunique()

        if active >= 1:
            speech_seconds += b - a

        if active >= 2:
            overlap_seconds += b - a

    duration = end - start

    result = {
        "clip_id": clip_id,
        "duration_seconds": duration,
        "turn_count": len(group),
        "speaker_count": (
            valid["gold_speaker_id"].nunique()
        ),
        "invalid_timestamps": len(invalid),
        "missing_speakers": len(missing_speakers),
        "empty_transcripts": len(empty_text),
        "duplicate_turns": int(duplicates),
        "same_speaker_overlaps": same_speaker_overlap,
        "overlap_flag_mismatches": len(
            flagged.symmetric_difference(
                actual_overlap
            )
        ),
        "speech_seconds": round(speech_seconds, 3),
        "overlap_seconds": round(overlap_seconds, 3),
        "unannotated_seconds": round(
            duration - speech_seconds, 3
        ),
        "speech_coverage": round(
            speech_seconds / duration * 100, 2
        ) if duration > 0 else None
    }

    results.append(result)

    print("\n" + "=" * 50)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nSPEAKER STATISTICS")

    valid["duration"] = (
        valid["end_seconds"]
        - valid["start_seconds"]
    )

    print(
        valid.groupby("gold_speaker_id")
        .agg(
            turns=("turn_id", "count"),
            speech_seconds=("duration", "sum")
        )
        .round(2)
        .to_string()
    )

pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "gold_validation.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nValidation report saved.")
