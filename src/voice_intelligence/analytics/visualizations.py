
import csv
import sqlite3
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt


PROJECT = Path("/content/AlgoNet")

DB = Path(
    "/content/drive/MyDrive/AlgoNet/database/algonet_phase6_v2.db"
)

ANALYTICS = PROJECT / "reports/analytics"
OUTPUT = ANALYTICS / "figures"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT / filename, dpi=160, bbox_inches="tight")
    plt.close()
    print("Created:", filename)


def run():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

    try:
        print("Generating visualizations...")

        # 1. Alignment rate per file
        rows = conn.execute("""
            SELECT source_file, assignment_rate
            FROM v_file_alignment_summary
            ORDER BY assignment_rate
        """).fetchall()

        plt.figure(figsize=(11, 7))
        plt.barh(
            [r[0] for r in rows],
            [r[1] or 0 for r in rows]
        )
        plt.xlabel("Assignment Rate (%)")
        plt.ylabel("Audio File")
        plt.title("Speaker Alignment Rate per File")
        plt.xlim(0, 100)
        save_chart("alignment_rate_per_file.png")

        # 2. Top 15 global speakers by word count
        rows = conn.execute("""
            SELECT global_speaker_id, total_words
            FROM v_global_speaker_summary
            ORDER BY total_words DESC
            LIMIT 15
        """).fetchall()

        plt.figure(figsize=(11, 7))
        plt.barh(
            [r[0] for r in reversed(rows)],
            [r[1] for r in reversed(rows)]
        )
        plt.xlabel("Number of Words")
        plt.ylabel("Global Speaker")
        plt.title("Top 15 Global Speakers by Word Count")
        save_chart("top_global_speakers.png")

        # 3. Speech activity over time (top 5 files)
        timeline = read_csv(
            ANALYTICS / "file_activity_timeline.csv"
        )

        file_totals = defaultdict(float)

        for row in timeline:
            file_totals[row["source_file"]] += float(
                row["speech_seconds"]
            )

        top_files = sorted(
            file_totals,
            key=file_totals.get,
            reverse=True
        )[:5]

        plt.figure(figsize=(12, 6))

        for filename in top_files:
            rows = [
                r for r in timeline
                if r["source_file"] == filename
            ]

            x = [
                int(r["start_seconds"]) / 60
                for r in rows
            ]

            y = [
                float(r["speech_seconds"])
                for r in rows
            ]

            plt.plot(x, y, marker=".", label=filename)

        plt.xlabel("Time (minutes)")
        plt.ylabel("Speech Duration (seconds)")
        plt.title("Speech Activity Over Time - Top 5 Files")
        plt.legend()
        save_chart("speech_activity_timeline.png")

        # 4. Speaker switches per file
        transitions = read_csv(
            ANALYTICS / "speaker_transitions.csv"
        )

        switches = defaultdict(int)

        for row in transitions:
            switches[row["source_file"]] += int(
                row["transition_count"]
            )

        switch_rows = sorted(
            switches.items(),
            key=lambda x: x[1],
            reverse=True
        )

        plt.figure(figsize=(11, 7))
        plt.barh(
            [r[0] for r in reversed(switch_rows)],
            [r[1] for r in reversed(switch_rows)]
        )
        plt.xlabel("Speaker Switch Count")
        plt.ylabel("Audio File")
        plt.title("Speaker Transitions per File")
        save_chart("speaker_switches_per_file.png")

        # 5. Exclusive turn duration distribution
        durations = [
            r[0] for r in conn.execute("""
                SELECT duration_seconds
                FROM diarization_turns
                WHERE turn_type = 'exclusive'
                AND duration_seconds > 0
            """).fetchall()
        ]

        plt.figure(figsize=(10, 6))
        plt.hist(durations, bins=50)
        plt.xlabel("Turn Duration (seconds)")
        plt.ylabel("Frequency")
        plt.title("Distribution of Speaker Turn Durations")
        save_chart("turn_duration_distribution.png")

        print("\n========== VISUALIZATION SUMMARY ==========")
        print("Total files:", 21)
        print("Charts generated:", 5)
        print("Output directory:", OUTPUT)

        print("\n========== GENERATED FILES ==========")

        for path in sorted(OUTPUT.glob("*.png")):
            print(
                path.name,
                f"{path.stat().st_size / 1024:.1f} KB"
            )

    finally:
        conn.close()


if __name__ == "__main__":
    run()
