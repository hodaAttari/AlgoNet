
import csv
import json
import sqlite3

from pathlib import Path
from itertools import combinations
from collections import defaultdict


PROJECT = Path("/content/AlgoNet")

DB = Path(
    "/content/drive/MyDrive/AlgoNet/database/algonet_phase6_v2.db"
)

OUTPUT = PROJECT / "reports/analytics"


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
        print("Loading cross-file analytics...")

        # 1. Global speaker presence in each file
        presence = fetch(conn, """
            SELECT
                sm.global_speaker_id,
                af.source_file,
                COUNT(DISTINCT sm.local_speaker_id) AS local_speaker_count,
                SUM(sm.embedding_count) AS embedding_count,
                ROUND(SUM(sm.speech_seconds), 2) AS mapping_speech_seconds

            FROM speaker_memberships sm

            JOIN audio_files af
                ON af.id = sm.audio_file_id

            GROUP BY sm.global_speaker_id, af.id

            ORDER BY sm.global_speaker_id, af.source_file
        """)

        # 2. Word statistics per speaker per file
        word_stats = fetch(conn, """
            SELECT
                tw.global_speaker_id,
                af.source_file,
                COUNT(*) AS total_words,
                ROUND(AVG(tw.probability), 4) AS avg_confidence

            FROM transcript_words tw

            JOIN transcript_segments ts
                ON ts.id = tw.segment_id

            JOIN audio_files af
                ON af.id = ts.audio_file_id

            WHERE tw.global_speaker_id IS NOT NULL

            GROUP BY tw.global_speaker_id, af.id
        """)

        # 3. Exclusive speech statistics per speaker per file
        turn_stats = fetch(conn, """
            SELECT
                sm.global_speaker_id,
                af.source_file,
                COUNT(dt.id) AS exclusive_turn_count,
                ROUND(
                    COALESCE(SUM(dt.duration_seconds), 0), 2
                ) AS exclusive_speech_seconds

            FROM diarization_turns dt

            JOIN speaker_memberships sm
                ON sm.local_speaker_id = dt.local_speaker_id

            JOIN audio_files af
                ON af.id = dt.audio_file_id

            WHERE dt.turn_type = 'exclusive'

            GROUP BY sm.global_speaker_id, af.id
        """)

        # 4. Merge per-file statistics
        combined = {}

        for row in presence:
            key = (
                row["global_speaker_id"],
                row["source_file"]
            )

            combined[key] = {
                **row,
                "total_words": 0,
                "avg_confidence": None,
                "exclusive_turn_count": 0,
                "exclusive_speech_seconds": 0,
            }

        for row in word_stats:
            key = (
                row["global_speaker_id"],
                row["source_file"]
            )

            if key in combined:
                combined[key].update({
                    "total_words": row["total_words"],
                    "avg_confidence": row["avg_confidence"],
                })

        for row in turn_stats:
            key = (
                row["global_speaker_id"],
                row["source_file"]
            )

            if key in combined:
                combined[key].update({
                    "exclusive_turn_count": row["exclusive_turn_count"],
                    "exclusive_speech_seconds": row[
                        "exclusive_speech_seconds"
                    ],
                })

        presence_rows = list(combined.values())

        # 5. Cross-file speaker summary
        speaker_groups = defaultdict(list)

        for row in presence_rows:
            speaker_groups[row["global_speaker_id"]].append(row)

        cross_file_rows = []

        for speaker_id, rows in speaker_groups.items():

            if len(rows) < 2:
                continue

            cross_file_rows.append({
                "global_speaker_id": speaker_id,
                "file_count": len(rows),
                "source_files": "; ".join(
                    sorted(r["source_file"] for r in rows)
                ),
                "total_words": sum(
                    r["total_words"] for r in rows
                ),
                "mapping_speech_seconds": round(
                    sum(r["mapping_speech_seconds"] for r in rows), 2
                ),
                "exclusive_speech_seconds": round(
                    sum(r["exclusive_speech_seconds"] for r in rows), 2
                ),
                "exclusive_turn_count": sum(
                    r["exclusive_turn_count"] for r in rows
                ),
            })

        cross_file_rows.sort(
            key=lambda r: r["file_count"],
            reverse=True
        )

        # 6. Shared speakers between file pairs
        pair_groups = defaultdict(set)

        for speaker_id, rows in speaker_groups.items():

            files = sorted(r["source_file"] for r in rows)

            if len(files) < 2:
                continue

            for file_a, file_b in combinations(files, 2):
                pair_groups[(file_a, file_b)].add(speaker_id)

        pair_rows = []

        for (file_a, file_b), speakers in sorted(pair_groups.items()):
            pair_rows.append({
                "file_a": file_a,
                "file_b": file_b,
                "shared_speaker_count": len(speakers),
                "shared_speakers": "; ".join(sorted(speakers)),
            })

        # 7. Per-file distribution
        file_rows = fetch(conn, """
            SELECT
                af.source_file,
                af.language,
                af.asr_word_count AS total_words,

                COUNT(DISTINCT sm.global_speaker_id)
                    AS global_speaker_count,

                COUNT(DISTINCT ls.local_speaker_id)
                    AS local_speaker_count,

                COUNT(DISTINCT CASE
                    WHEN sm.local_speaker_id IS NULL
                    THEN ls.local_speaker_id
                END) AS unmapped_local_speakers

            FROM audio_files af

            LEFT JOIN local_speakers ls
                ON ls.audio_file_id = af.id

            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = ls.local_speaker_id

            GROUP BY af.id
            ORDER BY af.source_file
        """)

        attributed_by_file = fetch(conn, """
            SELECT
                ts.audio_file_id,
                COUNT(*) AS attributed_words
            FROM transcript_words tw
            JOIN transcript_segments ts
                ON ts.id = tw.segment_id
            WHERE tw.global_speaker_id IS NOT NULL
            GROUP BY ts.audio_file_id
        """)

        attributed_map = {
            r["audio_file_id"]: r["attributed_words"]
            for r in attributed_by_file
        }

        file_ids = {
            r[0]: r[1]
            for r in conn.execute(
                "SELECT id, source_file FROM audio_files"
            )
        }

        attributed_map_by_name = {
            file_ids[r["audio_file_id"]]: r["attributed_words"]
            for r in attributed_by_file
        }

        for row in file_rows:
            row["attributed_words"] = attributed_map_by_name.get(
                row["source_file"], 0
            )

            row["unassigned_words"] = (
                (row["total_words"] or 0) - row["attributed_words"]
            )

        # 8. Validation
        total_speakers = conn.execute(
            "SELECT COUNT(*) FROM speakers"
        ).fetchone()[0]

        total_memberships = conn.execute(
            "SELECT COUNT(*) FROM speaker_memberships"
        ).fetchone()[0]

        total_local = conn.execute(
            "SELECT COUNT(*) FROM local_speakers"
        ).fetchone()[0]

        multi_file_count = len(cross_file_rows)

        file_distribution = defaultdict(int)

        for row in cross_file_rows:
            file_distribution[row["file_count"]] += 1

        summary = {
            "total_global_speakers": total_speakers,
            "total_local_speakers": total_local,
            "total_memberships": total_memberships,
            "cross_file_speakers": multi_file_count,
            "single_file_speakers": total_speakers - multi_file_count,
            "cross_file_distribution": dict(file_distribution),
            "shared_file_pairs": len(pair_rows),
            "speaker_file_presence_records": len(presence_rows),
        }

        # 9. Export
        export_csv(
            OUTPUT / "global_speaker_file_presence.csv",
            presence_rows
        )

        export_csv(
            OUTPUT / "cross_file_speaker_summary.csv",
            cross_file_rows
        )

        export_csv(
            OUTPUT / "shared_speaker_file_pairs.csv",
            pair_rows
        )

        export_csv(
            OUTPUT / "file_speaker_distribution.csv",
            file_rows
        )

        result = {
            "summary": summary,
            "cross_file_speakers": cross_file_rows,
            "speaker_file_presence": presence_rows,
            "shared_file_pairs": pair_rows,
            "file_distribution": file_rows,
        }

        (OUTPUT / "cross_file_analytics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # 10. Markdown report
        report = [
            "# Phase 7.3 - Cross-file Analytics",
            "",
            "## Dataset Summary",
            "",
        ]

        for key, value in summary.items():
            report.append(f"- **{key}:** {value}")

        report.extend([
            "",
            "## Cross-file Speakers",
            "",
            "| Speaker | Files | Words | Speech (s) |",
            "|---|---:|---:|---:|",
        ])

        for row in cross_file_rows:
            report.append(
                f"| {row['global_speaker_id']} "
                f"| {row['file_count']} "
                f"| {row['total_words']} "
                f"| {row['exclusive_speech_seconds']} |"
            )

        report.extend([
            "",
            "## Shared Speakers Between Files",
            "",
            "| File A | File B | Shared Speakers |",
            "|---|---|---:|",
        ])

        for row in pair_rows:
            report.append(
                f"| {row['file_a']} "
                f"| {row['file_b']} "
                f"| {row['shared_speaker_count']} |"
            )

        (OUTPUT / "cross_file_analytics_report.md").write_text(
            "\n".join(report),
            encoding="utf-8"
        )

        # 11. Console output
        print("\n========== CROSS-FILE SUMMARY ==========")
        print(json.dumps(summary, indent=2))

        print("\n========== CROSS-FILE SPEAKERS ==========")

        for row in cross_file_rows:
            print(
                row["global_speaker_id"],
                "| Files:", row["file_count"],
                "| Words:", row["total_words"],
                "| Speech:", row["exclusive_speech_seconds"]
            )

        print("\n========== SHARED FILE PAIRS ==========")

        for row in pair_rows:
            print(
                row["file_a"],
                "<->",
                row["file_b"],
                "| Shared:", row["shared_speaker_count"]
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
