
import json
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path("/content/AlgoNet")
DRIVE_ROOT = Path("/content/drive/MyDrive/AlgoNet")

ASR_PATH = DRIVE_ROOT / "asr/asr_manifest.json"
DIARIZATION_PATH = DRIVE_ROOT / "diarization/diarization_manifest.json"
MAPPING_PATH = DRIVE_ROOT / "speaker_matching/speaker_mapping.json"

OUTPUT_PATH = DRIVE_ROOT / "asr/speaker_attributed_transcript_exclusive.json"
REPORT_PATH = DRIVE_ROOT / "asr/speaker_alignment_exclusive_report.md"

MIN_COVERAGE = 0.50
MIN_MARGIN = 0.15


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temp_path.replace(path)


def build_global_mapping(mapping):
    result = {}

    for cluster in mapping["clusters"]:
        global_id = cluster["global_speaker_id"]

        for member in cluster["members"]:
            result[member["speaker_id"]] = global_id

    return result


def align_word(word, turns, local_to_global, segment_index, word_index):

    result = {
        **word,
        "local_speaker_id": None,
        "speaker_id": None,
        "alignment_status": None,
        "alignment_score": 0.0,
        "candidate_speakers": [],
        "segment_index": segment_index,
        "word_index": word_index,
    }

    try:
        start = float(word["start"])
        end = float(word["end"])

        if end < start:
            raise ValueError("Negative duration")

    except (KeyError, TypeError, ValueError):
        result["alignment_status"] = "invalid_timestamp"
        return result

    # Handle zero-duration words using point matching.
    if start == end:

        candidates = sorted({
            turn["local_speaker_id"]
            for turn in turns
            if turn["start_seconds"] <= start <= turn["end_seconds"]
        })

        result["candidate_speakers"] = candidates

        if len(candidates) == 1:
            local_id = candidates[0]

            if local_id not in local_to_global:
                result["alignment_status"] = "unmapped"
                return result

            result["local_speaker_id"] = local_id
            result["speaker_id"] = local_to_global[local_id]
            result["alignment_status"] = "assigned_point"
            result["alignment_score"] = 1.0

        elif len(candidates) > 1:
            result["alignment_status"] = "ambiguous"

        else:
            result["alignment_status"] = "no_overlap"

        return result

    duration = end - start
    overlaps = defaultdict(float)

    for turn in turns:

        overlap_start = max(start, turn["start_seconds"])
        overlap_end = min(end, turn["end_seconds"])

        overlap = max(0.0, overlap_end - overlap_start)

        if overlap > 0:
            overlaps[turn["local_speaker_id"]] += overlap

    if not overlaps:
        result["alignment_status"] = "no_overlap"
        return result

    ranked = sorted(
        overlaps.items(),
        key=lambda item: item[1],
        reverse=True
    )

    candidates = [speaker_id for speaker_id, _ in ranked]

    result["candidate_speakers"] = candidates

    best_id, best_overlap = ranked[0]

    best_score = min(best_overlap / duration, 1.0)

    second_score = (
        ranked[1][1] / duration
        if len(ranked) > 1
        else 0.0
    )

    margin = best_score - second_score

    result["alignment_score"] = round(best_score, 4)

    # Multiple competing speakers.
    if len(ranked) > 1 and (
        best_score < MIN_COVERAGE or margin < MIN_MARGIN
    ):
        result["alignment_status"] = "ambiguous"
        return result

    # Insufficient temporal coverage.
    if best_score < MIN_COVERAGE:
        result["alignment_status"] = "no_overlap"
        return result

    if best_id not in local_to_global:
        result["alignment_status"] = "unmapped"
        return result

    result["local_speaker_id"] = best_id
    result["speaker_id"] = local_to_global[best_id]
    result["alignment_status"] = "assigned"

    return result


def main():

    print("Loading manifests...")

    asr = load_json(ASR_PATH)
    diarization = load_json(DIARIZATION_PATH)
    mapping = load_json(MAPPING_PATH)

    diarization_index = {
        record["source_file"]: record
        for record in diarization["records"]
    }

    local_to_global = build_global_mapping(mapping)

    print("ASR files:", len(asr["records"]))
    print("Diarization files:", len(diarization_index))
    print("Global speakers:", len(mapping["clusters"]))
    print("Mapped local speakers:", len(local_to_global))

    output_records = []
    global_status = Counter()
    file_summaries = []

    for file_index, asr_record in enumerate(asr["records"], 1):

        source_file = asr_record["source_file"]

        print(
            f"\n[{file_index}/{len(asr['records'])}] "
            f"Aligning {source_file}"
        )

        if source_file not in diarization_index:
            raise ValueError(
                f"Missing diarization record: {source_file}"
            )

        diar_record = diarization_index[source_file]

        turns = diar_record["exclusive_speaker_turns"]

        file_record = {
            **asr_record,
            "segments": []
        }

        file_status = Counter()

        for segment_index, segment in enumerate(asr_record["segments"]):

            new_segment = {
                **segment,
                "words": []
            }

            for word_index, word in enumerate(segment["words"]):

                aligned = align_word(
                    word,
                    turns,
                    local_to_global,
                    segment_index,
                    word_index
                )

                status = aligned["alignment_status"]

                file_status[status] += 1
                global_status[status] += 1

                new_segment["words"].append(aligned)

            file_record["segments"].append(new_segment)

        output_records.append(file_record)

        total = sum(file_status.values())

        assigned = (
            file_status["assigned"]
            + file_status["assigned_point"]
        )

        rate = 100 * assigned / total if total else 0

        file_summaries.append({
            "source_file": source_file,
            "total_words": total,
            "assigned": assigned,
            "assignment_rate": round(rate, 2),
            "statuses": dict(file_status)
        })

        print(
            f"Words: {total} | "
            f"Assigned: {assigned} | "
            f"Rate: {rate:.2f}%"
        )

        # Save after every file.
        output = {
            "method": "exclusive_speaker_turns",
            "thresholds": {
                "min_coverage": MIN_COVERAGE,
                "min_margin": MIN_MARGIN
            },
            "total_files": len(asr["records"]),
            "completed_files": len(output_records),
            "summary": dict(global_status),
            "records": output_records
        }

        save_json(OUTPUT_PATH, output)

    total_words = sum(global_status.values())

    assigned = (
        global_status["assigned"]
        + global_status["assigned_point"]
    )

    assignment_rate = (
        100 * assigned / total_words
        if total_words else 0
    )

    report = [
        "# Exclusive Speaker Alignment Report",
        "",
        "## Configuration",
        f"- Method: Exclusive Speaker Turns",
        f"- Minimum coverage: {MIN_COVERAGE}",
        f"- Minimum margin: {MIN_MARGIN}",
        "",
        "## Overall Results",
        f"- Total files: {len(output_records)}",
        f"- Total words: {total_words}",
        f"- Assigned: {assigned}",
        f"- Assignment rate: {assignment_rate:.2f}%",
        "",
        "## Status Distribution",
    ]

    for status, count in global_status.items():
        report.append(f"- {status}: {count}")

    report.extend([
        "",
        "## Per-file Results",
        "",
        "| File | Words | Assigned | Rate |",
        "|---|---:|---:|---:|"
    ])

    for item in file_summaries:
        report.append(
            f"| {item['source_file']} "
            f"| {item['total_words']} "
            f"| {item['assigned']} "
            f"| {item['assignment_rate']}% |"
        )

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n========== FINAL REPORT ==========")
    print("Files:", len(output_records))
    print("Words:", total_words)
    print("Assigned:", assigned)
    print(f"Assignment rate: {assignment_rate:.2f}%")
    print("Statuses:", dict(global_status))
    print("Output:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
