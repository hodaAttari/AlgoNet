
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "data/nlp"
REPORT = ROOT / "reports/nlp"

segments = pd.read_csv(
    DATA / "normalized_segments.csv"
)

words = pd.read_csv(
    DATA / "normalized_words.csv"
)

segment_stats = segments.groupby(
    "source_file"
).agg(
    segment_count=("segment_id", "count"),
    normalized_word_count=(
        "normalized_word_count", "sum"
    )
)

word_stats = words.groupby(
    "source_file"
).agg(
    total_words=("word_id", "count"),
    mean_probability=("probability", "mean"),
    assignment_rate=("speaker_assigned", "mean"),
    local_speakers=("local_speaker_id", "nunique")
)

summary = segment_stats.join(word_stats)

summary["low_confidence_words"] = (
    words.assign(
        low_confidence=words["probability"] < 0.5
    )
    .groupby("source_file")["low_confidence"]
    .sum()
)

summary["low_confidence_rate"] = (
    summary["low_confidence_words"]
    / summary["total_words"]
)

summary = summary.sort_values(
    "mean_probability"
)

summary.to_csv(
    REPORT / "transcript_quality.csv",
    encoding="utf-8-sig"
)

print("\nTRANSCRIPT QUALITY REPORT\n")

print(
    summary.round(4).to_string()
)
