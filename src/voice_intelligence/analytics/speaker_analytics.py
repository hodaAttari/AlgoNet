
import csv
import json
import sqlite3

from pathlib import Path


PROJECT = Path("/content/AlgoNet")

DB = Path(
    "/content/drive/MyDrive/AlgoNet/database/algonet_phase6_v2.db"
)

OUTPUT = PROJECT / "reports/analytics"


def fetch_dicts(conn, query):
    cursor = conn.execute(query)
    columns = [item[0] for item in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def export_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    try:
        print("Loading speaker analytics...")

        # 1. Global speaker membership statistics
        memberships = fetch_dicts(conn, """
            SELECT
                sm.global_speaker_id,
                COUNT(DISTINCT sm.local_speaker_id) AS local_speaker_count,
                COUNT(DISTINCT af.source_file) AS file_count,
                SUM(sm.embedding_count) AS embedding_count,
                SUM(sm.speech_seconds) AS mapping_speech_seconds
            FROM speaker_memberships sm
            JOIN audio_files af ON af.id = sm.audio_file_id
            GROUP BY sm.global_speaker_id
        """)

        # 2. Transcript word statistics
        words = fetch_dicts(conn, """
            SELECT
                global_speaker_id,
                COUNT(*) AS total_words,
                ROUND(AVG(probability), 4) AS avg_confidence
            FROM transcript_words
            WHERE global_speaker_id IS NOT NULL
            GROUP BY global_speaker_id
        """)

        # 3. Exclusive diarization statistics
        turns = fetch_dicts(conn, """
            SELECT
                sm.global_speaker_id,
                COUNT(dt.id) AS exclusive_turn_count,
                ROUND(COALESCE(SUM(dt.duration_seconds), 0), 2)
                    AS exclusive_speech_seconds
            FROM speaker_memberships sm
            LEFT JOIN diarization_turns dt
                ON dt.local_speaker_id = sm.local_speaker_id
                AND dt.turn_type = 'exclusive'
            GROUP BY sm.global_speaker_id
        """)

        # 4. Merge global statistics
        membership_map = {
            r["global_speaker_id"]: r for r in memberships
        }

        word_map = {
            r["global_speaker_id"]: r for r in words
        }

        turn_map = {
            r["global_speaker_id"]: r for r in turns
        }

        global_rows = []

        for speaker in conn.execute("""
            SELECT global_speaker_id
            FROM speakers
            ORDER BY global_speaker_id
        """):

            sid = speaker["global_speaker_id"]

            m = membership_map.get(sid, {})
            w = word_map.get(sid, {})
            t = turn_map.get(sid, {})

            global_rows.append({
                "global_speaker_id": sid,
                "local_speaker_count": m.get("local_speaker_count", 0),
                "file_count": m.get("file_count", 0),
                "embedding_count": m.get("embedding_count", 0),
                "mapping_speech_seconds": round(
                    m.get("mapping_speech_seconds") or 0, 2
                ),
                "exclusive_turn_count": t.get("exclusive_turn_count", 0),
                "exclusive_speech_seconds": t.get(
                    "exclusive_speech_seconds", 0
                ),
                "total_words": w.get("total_words", 0),
                "avg_confidence": w.get("avg_confidence"),
            })

        global_rows.sort(
            key=lambda r: r["mapping_speech_seconds"],
            reverse=True
        )

        # 5. Local speaker statistics, including unmapped speakers
        local_rows = fetch_dicts(conn, """
            SELECT
                ls.local_speaker_id,
                af.source_file,
                ls.speaker_label,
                sm.global_speaker_id,

                SUM(CASE WHEN dt.turn_type = 'regular'
                    THEN 1 ELSE 0 END) AS regular_turn_count,

                ROUND(SUM(CASE WHEN dt.turn_type = 'regular'
                    THEN dt.duration_seconds ELSE 0 END), 2)
                    AS regular_speech_seconds,

                SUM(CASE WHEN dt.turn_type = 'exclusive'
                    THEN 1 ELSE 0 END) AS exclusive_turn_count,

                ROUND(SUM(CASE WHEN dt.turn_type = 'exclusive'
                    THEN dt.duration_seconds ELSE 0 END), 2)
                    AS exclusive_speech_seconds

            FROM local_speakers ls

            JOIN audio_files af
                ON af.id = ls.audio_file_id

            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = ls.local_speaker_id

            LEFT JOIN diarization_turns dt
                ON dt.local_speaker_id = ls.local_speaker_id

            GROUP BY ls.local_speaker_id
            ORDER BY af.source_file, ls.local_speaker_id
        """)

        # 6. Dataset validation statistics
        total_words = conn.execute(
            "SELECT COUNT(*) FROM transcript_words"
        ).fetchone()[0]

        attributed_words = conn.execute("""
            SELECT COUNT(*)
            FROM transcript_words
            WHERE global_speaker_id IS NOT NULL
        """).fetchone()[0]

        unassigned_words = total_words - attributed_words

        unmapped = [
            r for r in local_rows
            if r["global_speaker_id"] is None
        ]

        summary = {
            "global_speakers": len(global_rows),
            "local_speakers": len(local_rows),
            "memberships": conn.execute("SELECT COUNT(*) FROM speaker_memberships").fetchone()[0],
            "unmapped_local_speakers": len(unmapped),
            "total_words": total_words,
            "attributed_words": attributed_words,
            "unassigned_words": unassigned_words,
            "assignment_rate": round(
                attributed_words / total_words * 100, 2
            ) if total_words else 0,
        }

        # 7. Export results
        export_csv(
            OUTPUT / "global_speaker_analytics.csv",
            global_rows
        )

        export_csv(
            OUTPUT / "local_speaker_analytics.csv",
            local_rows
        )

        result = {
            "summary": summary,
            "global_speakers": global_rows,
            "local_speakers": local_rows,
        }

        (OUTPUT / "speaker_analytics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # 8. Generate report
        report = [
            "# Phase 7.2 - Speaker Analytics",
            "",
            "## Dataset Summary",
            "",
        ]

        for key, value in summary.items():
            report.append(f"- **{key}:** {value}")

        report.extend([
            "",
            "## Top 10 Global Speakers",
            "",
            "| Speaker | Files | Words | Mapping Speech (s) |",
            "|---|---:|---:|---:|",
        ])

        for r in global_rows[:10]:
            report.append(
                f"| {r['global_speaker_id']} "
                f"| {r['file_count']} "
                f"| {r['total_words']} "
                f"| {r['mapping_speech_seconds']} |"
            )

        report.extend([
            "",
            "## Unmapped Local Speakers",
            "",
        ])

        for r in unmapped:
            report.append(
                f"- {r['local_speaker_id']} ({r['source_file']})"
            )

        (OUTPUT / "speaker_analytics_report.md").write_text(
            "\n".join(report),
            encoding="utf-8"
        )

        print("\n========== SPEAKER ANALYTICS ==========")
        print(json.dumps(summary, indent=2))

        print("\n========== TOP 10 SPEAKERS ==========")

        for r in global_rows[:10]:
            print(
                r["global_speaker_id"],
                "| Files:", r["file_count"],
                "| Words:", r["total_words"],
                "| Speech:", r["mapping_speech_seconds"]
            )

        print("\nUnmapped speakers:")

        for r in unmapped:
            print(r["local_speaker_id"], r["source_file"])

        print("\n========== EXPORTS COMPLETED ==========")

        for path in OUTPUT.iterdir():
            if path.is_file():
                print(path.name, f"{path.stat().st_size / 1024:.1f} KB")

    finally:
        conn.close()


if __name__ == "__main__":
    run()
