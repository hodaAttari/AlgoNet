import argparse
import csv
import json
import statistics

from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

INPUT = ROOT / "data/nlp/normalized_words.csv"
OUTPUT = ROOT / "data/nlp/reconstructed_turns.csv"

REPORT_DIR = ROOT / "reports/nlp"


def parse_number(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (ValueError, TypeError):
        return None


def load_words():
    with open(INPUT, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["_start"] = parse_number(row["start_seconds"])
        row["_end"] = parse_number(row["end_seconds"])

        row["_local"] = row["local_speaker_id"].strip() or None
        row["_global"] = row["global_speaker_id"].strip() or None

        row["_prob"] = parse_number(row["probability"])
        row["_alignment"] = parse_number(row["alignment_score"])

        row["_text"] = (
            row["normalized_word"].strip()
            or row["raw_word"].strip()
        )

        row["_overlap_known"] = False
        row["_overlap_unassigned"] = False
        row["_overlap_assigned"] = False

    return rows


def detect_word_overlaps(words):
    by_file = defaultdict(list)

    for word in words:
        by_file[word["source_file"]].append(word)

    for file_words in by_file.values():

        ordered = sorted(
            file_words,
            key=lambda w: (w["_start"], w["_end"])
        )

        active = []

        for current in ordered:

            active = [
                previous
                for previous in active
                if previous["_end"] > current["_start"]
            ]

            if current["_end"] <= current["_start"]:
                continue

            for previous in active:

                overlap_start = max(
                    previous["_start"],
                    current["_start"]
                )

                overlap_end = min(
                    previous["_end"],
                    current["_end"]
                )

                if overlap_end <= overlap_start:
                    continue

                previous_speaker = previous["_local"]
                current_speaker = current["_local"]

                if previous_speaker and current_speaker:

                    if previous_speaker != current_speaker:
                        previous["_overlap_known"] = True
                        current["_overlap_known"] = True

                elif previous_speaker and not current_speaker:

                    previous["_overlap_unassigned"] = True
                    current["_overlap_assigned"] = True

                elif current_speaker and not previous_speaker:

                    current["_overlap_unassigned"] = True
                    previous["_overlap_assigned"] = True

            active.append(current)


def split_by_gap(records, max_gap):

    records = sorted(
        records,
        key=lambda w: (
            w["_start"],
            w["_end"],
            int(w["word_index"]),
            int(w["word_id"])
        )
    )

    groups = []
    current = []
    current_end = None

    for word in records:

        if current:

            gap = word["_start"] - current_end

            if gap > max_gap:
                groups.append(current)
                current = []

        current.append(word)

        current_end = (
            word["_end"]
            if current_end is None or not current
            else max(current_end, word["_end"])
        )

    if current:
        groups.append(current)

    return groups


def build_groups(words, max_gap):

    speaker_buckets = defaultdict(list)
    unassigned_buckets = defaultdict(list)

    for word in words:

        if word["_local"]:

            key = (
                word["source_file"],
                word["audio_file_id"],
                word["_local"]
            )

            speaker_buckets[key].append(word)

        else:

            key = (
                word["source_file"],
                word["audio_file_id"],
                word["segment_id"]
            )

            unassigned_buckets[key].append(word)

    result = []

    for records in speaker_buckets.values():

        for group in split_by_gap(records, max_gap):
            result.append(("speaker_turn", group))

    for records in unassigned_buckets.values():

        for group in split_by_gap(records, max_gap):
            result.append(("unassigned_span", group))

    result.sort(
        key=lambda item: (
            item[1][0]["source_file"],
            min(w["_start"] for w in item[1]),
            min(int(w["word_id"]) for w in item[1])
        )
    )

    return result


def make_turn(turn_id, turn_type, words):

    start = min(w["_start"] for w in words)
    end = max(w["_end"] for w in words)

    local_speakers = {
        w["_local"] for w in words if w["_local"]
    }

    global_speakers = sorted({
        w["_global"] for w in words if w["_global"]
    })

    statuses = Counter(
        w["alignment_status"] for w in words
    )

    probabilities = [
        w["_prob"] for w in words
        if w["_prob"] is not None
    ]

    alignment_scores = [
        w["_alignment"] for w in words
        if w["_alignment"] is not None
    ]

    known_overlap = any(
        w["_overlap_known"] for w in words
    )

    unassigned_overlap = any(
        w["_overlap_unassigned"] for w in words
    )

    assigned_overlap = any(
        w["_overlap_assigned"] for w in words
    )

    normalized_text = " ".join(
        w["_text"] for w in words if w["_text"]
    )

    raw_text = " ".join(
        w["raw_word"].strip()
        for w in words if w["raw_word"].strip()
    )

    return {
        "turn_id": turn_id,
        "source_file": words[0]["source_file"],
        "audio_file_id": words[0]["audio_file_id"],
        "turn_type": turn_type,
        "local_speaker_id": (
            next(iter(local_speakers))
            if len(local_speakers) == 1 else ""
        ),
        "global_speaker_id": (
            global_speakers[0]
            if len(global_speakers) == 1 else ""
        ),
        "global_speaker_ids": json.dumps(
            global_speakers,
            ensure_ascii=False
        ),
        "start_seconds": round(start, 3),
        "end_seconds": round(end, 3),
        "duration_seconds": round(end - start, 3),
        "text": normalized_text,
        "raw_text": raw_text,
        "word_count": len(words),
        "mean_probability": (
            round(statistics.mean(probabilities), 4)
            if probabilities else ""
        ),
        "min_probability": (
            round(min(probabilities), 4)
            if probabilities else ""
        ),
        "mean_alignment_score": (
            round(statistics.mean(alignment_scores), 4)
            if alignment_scores else ""
        ),
        "alignment_status_counts": json.dumps(
            dict(statuses),
            ensure_ascii=False
        ),
        "segment_ids": json.dumps(
            sorted({w["segment_id"] for w in words}),
            ensure_ascii=False
        ),
        "word_ids": json.dumps(
            [w["word_id"] for w in words]
        ),
        "has_overlap": (
            known_overlap or unassigned_overlap or assigned_overlap
        ),
        "overlap_with_known_speaker": known_overlap,
        "overlap_with_unassigned": unassigned_overlap,
        "overlap_with_assigned_speaker": assigned_overlap,
        "is_unassigned": turn_type == "unassigned_span"
    }


def save_csv(path, rows):

    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    with open(path, "w", encoding="utf-8-sig", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-gap",
        type=float,
        default=1.0
    )

    args = parser.parse_args()

    if args.max_gap < 0:
        raise ValueError("max-gap cannot be negative")

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    words = load_words()

    if any(
        w["_start"] is None
        or w["_end"] is None
        or w["_end"] < w["_start"]
        for w in words
    ):
        raise ValueError("Invalid timestamps found")

    detect_word_overlaps(words)

    groups = build_groups(words, args.max_gap)

    turns = []

    for index, (turn_type, group) in enumerate(groups, 1):

        turns.append(
            make_turn(
                f"TURN_{index:06d}",
                turn_type,
                group
            )
        )

    save_csv(OUTPUT, turns)

    files = sorted({
        w["source_file"] for w in words
    })

    statistics_rows = []

    for filename in files:

        file_words = [
            w for w in words
            if w["source_file"] == filename
        ]

        file_turns = [
            t for t in turns
            if t["source_file"] == filename
        ]

        speaker_turns = [
            t for t in file_turns
            if t["turn_type"] == "speaker_turn"
        ]

        unknown_spans = [
            t for t in file_turns
            if t["turn_type"] == "unassigned_span"
        ]

        durations = [
            t["duration_seconds"]
            for t in speaker_turns
        ]

        statistics_rows.append({
            "source_file": filename,
            "total_words": len(file_words),
            "assigned_words": sum(
                bool(w["_local"]) for w in file_words
            ),
            "unassigned_words": sum(
                not bool(w["_local"]) for w in file_words
            ),
            "speaker_turns": len(speaker_turns),
            "unassigned_spans": len(unknown_spans),
            "local_speakers": len({
                w["_local"] for w in file_words
                if w["_local"]
            }),
            "overlap_speaker_turns": sum(
                bool(t["overlap_with_known_speaker"])
                for t in speaker_turns
            ),
            "overlap_unassigned_spans": sum(
                bool(t["overlap_with_assigned_speaker"])
                for t in unknown_spans
            ),
            "mean_turn_duration": (
                round(statistics.mean(durations), 3)
                if durations else 0
            )
        })

    save_csv(
        REPORT_DIR / "conversation_statistics.csv",
        statistics_rows
    )

    speaker_turns = [
        t for t in turns
        if t["turn_type"] == "speaker_turn"
    ]

    unknown_spans = [
        t for t in turns
        if t["turn_type"] == "unassigned_span"
    ]

    quality = {
        "max_gap_seconds": args.max_gap,
        "total_files": len(files),
        "total_words": len(words),
        "assigned_words": sum(
            bool(w["_local"]) for w in words
        ),
        "unassigned_words": sum(
            not bool(w["_local"]) for w in words
        ),
        "point_duration_words": sum(
            w["_start"] == w["_end"] for w in words
        ),
        "total_turns": len(turns),
        "speaker_turns": len(speaker_turns),
        "unassigned_spans": len(unknown_spans),
        "speaker_turns_with_known_overlap": sum(
            bool(t["overlap_with_known_speaker"])
            for t in speaker_turns
        ),
        "speaker_turns_with_unassigned_overlap": sum(
            bool(t["overlap_with_unassigned"])
            for t in speaker_turns
        ),
        "unassigned_spans_overlapping_assigned": sum(
            bool(t["overlap_with_assigned_speaker"])
            for t in unknown_spans
        ),
        "output_file": str(OUTPUT)
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_DIR / "reconstruction_quality.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            quality,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== RECONSTRUCTION SUMMARY ==========")

    for key, value in quality.items():
        print(f"{key}: {value}")

    print("\n========== OUTPUT FILES ==========")
    print(OUTPUT)
    print(REPORT_DIR / "conversation_statistics.csv")
    print(REPORT_DIR / "reconstruction_quality.json")


if __name__ == "__main__":
    main()
