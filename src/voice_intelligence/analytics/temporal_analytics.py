
import csv
import json
import sqlite3
import math

from pathlib import Path
from collections import defaultdict


PROJECT = Path("/content/AlgoNet")

DB = Path(
    "/content/drive/MyDrive/AlgoNet/database/algonet_phase6_v2.db"
)

OUTPUT = PROJECT / "reports/analytics"

BIN_SIZE = 60  # One-minute intervals


def fetch(conn, query):
    cursor = conn.execute(query)
    columns = [c[0] for c in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def export_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

    try:
        print("Loading temporal analytics...")

        # 1. Load audio files
        files = fetch(conn, """
            SELECT id, source_file, duration_seconds
            FROM audio_files
            ORDER BY source_file
        """)

        file_info = {
            r["source_file"]: r for r in files
        }

        # 2. Load exclusive speaker turns
        turns = fetch(conn, """
            SELECT
                af.source_file,
                dt.local_speaker_id,
                dt.speaker_label,
                sm.global_speaker_id,
                dt.start_seconds,
                dt.end_seconds,
                dt.duration_seconds

            FROM diarization_turns dt

            JOIN audio_files af
                ON af.id = dt.audio_file_id

            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = dt.local_speaker_id

            WHERE dt.turn_type = 'exclusive'

            ORDER BY
                af.source_file,
                dt.start_seconds,
                dt.end_seconds
        """)

        # 3. Load transcript words
        words = fetch(conn, """
            SELECT
                af.source_file,
                tw.word,
                tw.start_seconds,
                tw.end_seconds,
                tw.probability,
                tw.local_speaker_id,
                tw.global_speaker_id,
                tw.alignment_status

            FROM transcript_words tw

            JOIN transcript_segments ts
                ON ts.id = tw.segment_id

            JOIN audio_files af
                ON af.id = ts.audio_file_id

            ORDER BY af.source_file, tw.start_seconds
        """)

        # 4. Initialize one-minute timeline
        timeline = {}

        for file in files:

            filename = file["source_file"]
            duration = file["duration_seconds"] or 0

            bin_count = max(1, math.ceil(duration / BIN_SIZE))

            for i in range(bin_count):

                key = (filename, i)

                timeline[key] = {
                    "source_file": filename,
                    "bin_index": i,
                    "start_seconds": i * BIN_SIZE,
                    "end_seconds": min(
                        (i + 1) * BIN_SIZE, duration
                    ),
                    "speech_seconds": 0.0,
                    "turn_count": 0,
                    "active_speakers": set(),
                    "total_words": 0,
                    "attributed_words": 0,
                    "unassigned_words": 0,
                    "confidence_sum": 0.0,
                    "confidence_count": 0,
                }

        speaker_timeline = {}
        turn_stats = defaultdict(lambda: {
            "turn_count": 0,
            "total_speech_seconds": 0.0,
            "longest_turn_seconds": 0.0,
            "first_speech_seconds": None,
            "last_speech_seconds": 0.0,
        })

        transitions = defaultdict(lambda: {
            "transition_count": 0,
            "total_gap_seconds": 0.0,
        })

        # 5. Process exclusive turns
        previous_turn = {}

        for turn in turns:

            filename = turn["source_file"]
            local_id = turn["local_speaker_id"]
            global_id = turn["global_speaker_id"]

            duration = file_info[filename]["duration_seconds"]

            start = max(0, turn["start_seconds"])
            end = min(duration, turn["end_seconds"])

            if start > duration:
                continue

            if end < start:
                continue

            start_bin = min(
                int(start // BIN_SIZE),
                max(0, math.ceil(duration / BIN_SIZE) - 1)
            )

            timeline[(filename, start_bin)]["turn_count"] += 1

            speaker_key = (filename, local_id, start_bin)

            if speaker_key not in speaker_timeline:
                speaker_timeline[speaker_key] = {
                    "source_file": filename,
                    "local_speaker_id": local_id,
                    "global_speaker_id": global_id,
                    "bin_index": start_bin,
                    "start_seconds": start_bin * BIN_SIZE,
                    "end_seconds": min(
                        (start_bin + 1) * BIN_SIZE, duration
                    ),
                    "speech_seconds": 0.0,
                    "turn_count": 0,
                    "word_count": 0,
                    "attributed_words": 0,
                }

            speaker_timeline[speaker_key]["turn_count"] += 1

            # Distribute speech duration across bins
            if end > start:

                first_bin = int(start // BIN_SIZE)
                last_bin = int((end - 1e-9) // BIN_SIZE)

                for bin_index in range(first_bin, last_bin + 1):

                    key = (filename, bin_index)

                    if key not in timeline:
                        continue

                    bin_start = bin_index * BIN_SIZE
                    bin_end = min(
                        (bin_index + 1) * BIN_SIZE, duration
                    )

                    overlap = max(
                        0,
                        min(end, bin_end) - max(start, bin_start)
                    )

                    timeline[key]["speech_seconds"] += overlap

                    timeline[key]["active_speakers"].add(local_id)

                    skey = (filename, local_id, bin_index)

                    if skey not in speaker_timeline:
                        speaker_timeline[skey] = {
                            "source_file": filename,
                            "local_speaker_id": local_id,
                            "global_speaker_id": global_id,
                            "bin_index": bin_index,
                            "start_seconds": bin_start,
                            "end_seconds": bin_end,
                            "speech_seconds": 0.0,
                            "turn_count": 0,
                            "word_count": 0,
                            "attributed_words": 0,
                        }

                    speaker_timeline[skey][
                        "speech_seconds"
                    ] += overlap

            # Per-speaker statistics
            stats = turn_stats[(filename, local_id)]

            actual_duration = max(0, end - start)

            stats["turn_count"] += 1
            stats["total_speech_seconds"] += actual_duration

            stats["longest_turn_seconds"] = max(
                stats["longest_turn_seconds"],
                actual_duration
            )

            if stats["first_speech_seconds"] is None:
                stats["first_speech_seconds"] = start
            else:
                stats["first_speech_seconds"] = min(
                    stats["first_speech_seconds"], start
                )

            stats["last_speech_seconds"] = max(
                stats["last_speech_seconds"], end
            )

            # Speaker transitions
            previous = previous_turn.get(filename)

            if previous and previous["local_speaker_id"] != local_id:

                pair = (
                    filename,
                    previous["local_speaker_id"],
                    local_id
                )

                transitions[pair]["transition_count"] += 1

                transitions[pair]["total_gap_seconds"] += max(
                    0, start - previous["end_seconds"]
                )

            previous_turn[filename] = {
                "local_speaker_id": local_id,
                "end_seconds": end,
            }

        # 6. Process transcript words
        zero_duration_words = 0

        for word in words:

            filename = word["source_file"]

            duration = file_info[filename]["duration_seconds"] or 0

            start = max(0, word["start_seconds"])
            end = max(start, word["end_seconds"])

            if start > duration:
                continue

            midpoint = (start + end) / 2

            bin_index = min(
                int(midpoint // BIN_SIZE),
                max(0, math.ceil(duration / BIN_SIZE) - 1)
            )

            row = timeline[(filename, bin_index)]

            row["total_words"] += 1

            if word["start_seconds"] == word["end_seconds"]:
                zero_duration_words += 1

            if word["global_speaker_id"] is not None:
                row["attributed_words"] += 1
            else:
                row["unassigned_words"] += 1

            if word["probability"] is not None:
                row["confidence_sum"] += word["probability"]
                row["confidence_count"] += 1

            local_id = word["local_speaker_id"]

            if local_id is not None:

                skey = (filename, local_id, bin_index)

                if skey not in speaker_timeline:
                    speaker_timeline[skey] = {
                        "source_file": filename,
                        "local_speaker_id": local_id,
                        "global_speaker_id": None,
                        "bin_index": bin_index,
                        "start_seconds": bin_index * BIN_SIZE,
                        "end_seconds": min(
                            (bin_index + 1) * BIN_SIZE, duration
                        ),
                        "speech_seconds": 0.0,
                        "turn_count": 0,
                        "word_count": 0,
                        "attributed_words": 0,
                    }

                speaker_timeline[skey]["word_count"] += 1

                if word["global_speaker_id"] is not None:
                    speaker_timeline[skey]["attributed_words"] += 1

        # 7. Prepare timeline exports
        timeline_rows = []

        for row in timeline.values():

            count = row["confidence_count"]

            timeline_rows.append({
                "source_file": row["source_file"],
                "bin_index": row["bin_index"],
                "start_seconds": row["start_seconds"],
                "end_seconds": row["end_seconds"],
                "speech_seconds": round(
                    row["speech_seconds"], 2
                ),
                "turn_count": row["turn_count"],
                "active_speaker_count": len(
                    row["active_speakers"]
                ),
                "total_words": row["total_words"],
                "attributed_words": row["attributed_words"],
                "unassigned_words": row["unassigned_words"],
                "avg_confidence": round(
                    row["confidence_sum"] / count, 4
                ) if count else None,
            })

        speaker_rows = []

        for row in speaker_timeline.values():

            speaker_rows.append({
                **row,
                "speech_seconds": round(
                    row["speech_seconds"], 2
                ),
            })

        speaker_rows.sort(
            key=lambda r: (
                r["source_file"],
                r["bin_index"],
                r["local_speaker_id"]
            )
        )

        timeline_rows.sort(
            key=lambda r: (
                r["source_file"],
                r["bin_index"]
            )
        )

        # 8. Prepare speaker turn statistics
        speaker_stats_rows = []

        for (filename, local_id), stats in turn_stats.items():

            membership = conn.execute("""
                SELECT global_speaker_id
                FROM speaker_memberships
                WHERE local_speaker_id = ?
            """, (local_id,)).fetchone()

            speaker_stats_rows.append({
                "source_file": filename,
                "local_speaker_id": local_id,
                "global_speaker_id": (
                    membership[0] if membership else None
                ),
                "turn_count": stats["turn_count"],
                "total_speech_seconds": round(
                    stats["total_speech_seconds"], 2
                ),
                "average_turn_seconds": round(
                    stats["total_speech_seconds"]
                    / stats["turn_count"], 2
                ) if stats["turn_count"] else 0,
                "longest_turn_seconds": round(
                    stats["longest_turn_seconds"], 2
                ),
                "first_speech_seconds": round(
                    stats["first_speech_seconds"], 2
                ),
                "last_speech_seconds": round(
                    stats["last_speech_seconds"], 2
                ),
            })

        speaker_stats_rows.sort(
            key=lambda r: r["total_speech_seconds"],
            reverse=True
        )

        # 9. Prepare transition statistics
        transition_rows = []

        for (filename, source, target), stats in transitions.items():

            transition_rows.append({
                "source_file": filename,
                "from_local_speaker": source,
                "to_local_speaker": target,
                "transition_count": stats["transition_count"],
                "average_gap_seconds": round(
                    stats["total_gap_seconds"]
                    / stats["transition_count"], 3
                ),
            })

        transition_rows.sort(
            key=lambda r: r["transition_count"],
            reverse=True
        )

        # 10. Summary
        total_words = len(words)

        attributed_words = sum(
            r["attributed_words"] for r in timeline.values()
        )

        total_speech = sum(
            r["speech_seconds"] for r in timeline.values()
        )

        total_switches = sum(
            r["transition_count"] for r in transitions.values()
        )

        summary = {
            "files": len(files),
            "bin_size_seconds": BIN_SIZE,
            "exclusive_turns": len(turns),
            "exclusive_speech_seconds": round(total_speech, 2),
            "speaker_switches": total_switches,
            "total_words": total_words,
            "attributed_words": attributed_words,
            "unassigned_words": total_words - attributed_words,
            "zero_duration_words": zero_duration_words,
            "timeline_bins": len(timeline_rows),
        }

        # 11. Export CSV files
        export_csv(
            OUTPUT / "file_activity_timeline.csv",
            timeline_rows
        )

        export_csv(
            OUTPUT / "speaker_activity_timeline.csv",
            speaker_rows
        )

        export_csv(
            OUTPUT / "speaker_turn_statistics.csv",
            speaker_stats_rows
        )

        export_csv(
            OUTPUT / "speaker_transitions.csv",
            transition_rows
        )

        # 12. Export JSON
        result = {
            "summary": summary,
            "file_timeline": timeline_rows,
            "speaker_timeline": speaker_rows,
            "speaker_turn_statistics": speaker_stats_rows,
            "speaker_transitions": transition_rows,
        }

        (OUTPUT / "temporal_analytics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # 13. Markdown report
        report = [
            "# Phase 7.4 - Temporal Analytics",
            "",
            "## Dataset Summary",
            "",
        ]

        for key, value in summary.items():
            report.append(f"- **{key}:** {value}")

        report.extend([
            "",
            "## Top 10 Speakers by Speech Duration",
            "",
            "| Speaker | File | Turns | Speech (s) | Average Turn (s) |",
            "|---|---|---:|---:|---:|",
        ])

        for r in speaker_stats_rows[:10]:
            report.append(
                f"| {r['global_speaker_id'] or r['local_speaker_id']} "
                f"| {r['source_file']} "
                f"| {r['turn_count']} "
                f"| {r['total_speech_seconds']} "
                f"| {r['average_turn_seconds']} |"
            )

        report.extend([
            "",
            "## Most Frequent Speaker Transitions",
            "",
            "| File | From | To | Count |",
            "|---|---|---|---:|",
        ])

        for r in transition_rows[:20]:
            report.append(
                f"| {r['source_file']} "
                f"| {r['from_local_speaker']} "
                f"| {r['to_local_speaker']} "
                f"| {r['transition_count']} |"
            )

        (OUTPUT / "temporal_analytics_report.md").write_text(
            "\n".join(report),
            encoding="utf-8"
        )

        # 14. Console output
        print("\n========== TEMPORAL SUMMARY ==========")
        print(json.dumps(summary, indent=2))

        print("\n========== TOP 10 SPEAKERS ==========")

        for r in speaker_stats_rows[:10]:
            print(
                r["global_speaker_id"] or r["local_speaker_id"],
                "| File:", r["source_file"],
                "| Turns:", r["turn_count"],
                "| Speech:", r["total_speech_seconds"],
                "| Avg:", r["average_turn_seconds"]
            )

        print("\n========== TOP TRANSITIONS ==========")

        for r in transition_rows[:10]:
            print(
                r["source_file"],
                "|", r["from_local_speaker"],
                "->", r["to_local_speaker"],
                "| Count:", r["transition_count"]
            )

        print("\n========== EXPORTS COMPLETED ==========")

        for path in sorted(OUTPUT.glob("*")):
            if path.is_file():
                print(
                    path.name,
                    f"{path.stat().st_size / 1024:.1f} KB"
                )

    finally:
        conn.close()


if __name__ == "__main__":
    run()
