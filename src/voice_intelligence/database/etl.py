
import json
import sqlite3

from pathlib import Path
from collections import Counter


PROJECT = Path("/content/AlgoNet")
DRIVE = Path("/content/drive/MyDrive/AlgoNet")

SCHEMA = PROJECT / "src/voice_intelligence/database/schema.sql"
DB = DRIVE / "database/algonet_phase6_v2.db"

ASR = DRIVE / "asr/asr_manifest.json"
DIAR = PROJECT / "reports/diarization/diarization_manifest.json"
MAPPING = PROJECT / "reports/speaker_matching/speaker_mapping.json"
ALIGNMENT = DRIVE / "asr/speaker_attributed_transcript_exclusive.json"


def load(path):
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(path.read_text(encoding="utf-8"))


def run_etl():

    asr = load(ASR)
    diar = load(DIAR)
    mapping = load(MAPPING)
    alignment = load(ALIGNMENT)

    asr_records = {r["source_file"]: r for r in asr["records"]}
    diar_records = {r["source_file"]: r for r in diar["records"]}
    alignment_records = {
        r["source_file"]: r for r in alignment["records"]
    }

    files = sorted(asr_records)

    if not (
        set(files) == set(diar_records)
        == set(alignment_records)
    ):
        raise ValueError("Source file mismatch between manifests")

    clusters = mapping["clusters"]

    speaker_ids = {
        c["global_speaker_id"] for c in clusters
    }

    memberships = {}

    for cluster in clusters:
        for member in cluster["members"]:

            local_id = member["speaker_id"]

            if local_id in memberships:
                raise ValueError(f"Duplicate local speaker: {local_id}")

            memberships[local_id] = (
                cluster["global_speaker_id"],
                member
            )

    # Build complete local speaker inventory from diarization.
    local_speakers = {}

    for filename, record in diar_records.items():

        label_by_id = {}

        for turn in record.get("speaker_turns", []):
            label_by_id[turn["local_speaker_id"]] = turn.get("speaker_label")

        for local_id in record["speakers"]:

            if local_id in local_speakers:
                raise ValueError(f"Duplicate local speaker: {local_id}")

            prefix = Path(filename).stem + "_"
            fallback_label = (
                local_id[len(prefix):]
                if local_id.startswith(prefix)
                else local_id
            )

            local_speakers[local_id] = (
                filename,
                label_by_id.get(local_id) or fallback_label
            )

    unknown_members = set(memberships) - set(local_speakers)

    if unknown_members:
        raise ValueError(f"Mapping contains unknown speakers: {unknown_members}")

    for local_id, (_, member) in memberships.items():
        if member["source_file"] != local_speakers[local_id][0]:
            raise ValueError(f"Source file mismatch: {local_id}")

    conn = sqlite3.connect(DB)
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        conn.execute("BEGIN IMMEDIATE")

        # Rebuild imported data transactionally.
        for table in [
            "transcript_words",
            "transcript_segments",
            "diarization_turns",
            "speaker_review_decisions",
            "speaker_memberships",
            "local_speakers",
            "speakers",
            "audio_files",
            "processing_runs",
        ]:
            conn.execute(f"DELETE FROM {table}")

        # 1. Speakers
        conn.executemany("""
            INSERT INTO speakers (
                global_speaker_id,
                declared_member_count,
                min_internal_similarity,
                mean_internal_similarity
            ) VALUES (?, ?, ?, ?)
        """, [
            (
                c["global_speaker_id"],
                c["member_count"],
                c["min_internal_similarity"],
                c["mean_internal_similarity"],
            )
            for c in clusters
        ])

        # 2. Audio files
        for filename in files:

            a = asr_records[filename]
            d = diar_records[filename]
            t = alignment_records[filename]

            conn.execute("""
                INSERT INTO audio_files (
                    source_file,
                    standardized_file,
                    duration_seconds,
                    language,
                    language_probability,
                    asr_processing_seconds,
                    diarization_processing_seconds,
                    asr_segment_count,
                    asr_word_count,
                    speaker_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                filename,
                t.get("standardized_file"),
                d.get("duration_seconds"),
                t.get("language"),
                t.get("language_probability"),
                a.get("processing_seconds"),
                d.get("processing_seconds"),
                a.get("segment_count"),
                a.get("word_count"),
                d.get("speaker_count"),
            ))

        file_ids = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT source_file, id FROM audio_files"
            )
        }

        # 3. All local speakers (mapped and unmapped)
        conn.executemany(
            '''
            INSERT INTO local_speakers (
                local_speaker_id,
                audio_file_id,
                speaker_label
            ) VALUES (?, ?, ?)
            ''',
            [
                (local_id, file_ids[filename], label)
                for local_id, (filename, label)
                in sorted(local_speakers.items())
            ]
        )

        # 4. Speaker memberships
        membership_rows = []

        for local_id, (global_id, member) in memberships.items():

            filename = member["source_file"]

            membership_rows.append((
                local_id,
                file_ids[filename],
                global_id,
                member["embedding_count"],
                member["speech_seconds"],
            ))

        conn.executemany("""
            INSERT INTO speaker_memberships (
                local_speaker_id,
                audio_file_id,
                global_speaker_id,
                embedding_count,
                speech_seconds
            ) VALUES (?, ?, ?, ?, ?)
        """, membership_rows)

        # 4. Manual review decisions
        conn.executemany("""
            INSERT INTO speaker_review_decisions (
                original_global_speaker_id,
                separated_local_speaker_id,
                new_global_speaker_id,
                decision
            ) VALUES (?, ?, ?, ?)
        """, [
            (
                r["original_global_id"],
                r["separated_speaker"],
                r["new_global_id"],
                r["decision"],
            )
            for r in mapping["manual_review_decisions"]
        ])

        # 5. Diarization turns
        turn_count = Counter()

        for filename, record in diar_records.items():

            for turn_type, key in [
                ("regular", "speaker_turns"),
                ("exclusive", "exclusive_speaker_turns"),
            ]:

                for index, turn in enumerate(record[key]):

                    conn.execute("""
                        INSERT INTO diarization_turns (
                            audio_file_id,
                            local_speaker_id,
                            speaker_label,
                            turn_type,
                            turn_index,
                            start_seconds,
                            end_seconds,
                            duration_seconds
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        file_ids[filename],
                        turn["local_speaker_id"],
                        turn["speaker_label"],
                        turn_type,
                        index,
                        turn["start_seconds"],
                        turn["end_seconds"],
                        turn["duration_seconds"],
                    ))

                    turn_count[turn_type] += 1

        # 6. Transcript segments and words
        word_count = 0
        status_count = Counter()

        for filename, record in alignment_records.items():

            for segment_index, segment in enumerate(record["segments"]):

                cursor = conn.execute("""
                    INSERT INTO transcript_segments (
                        audio_file_id,
                        segment_index,
                        start_seconds,
                        end_seconds,
                        text
                    ) VALUES (?, ?, ?, ?, ?)
                """, (
                    file_ids[filename],
                    segment_index,
                    segment["start"],
                    segment["end"],
                    segment["text"],
                ))

                segment_id = cursor.lastrowid

                for word_index, word in enumerate(segment["words"]):

                    status = word["alignment_status"]

                    local_id = word.get("local_speaker_id")
                    global_id = word.get("speaker_id")

                    if local_id and local_id not in local_speakers:
                        raise ValueError(
                            f"Unknown local speaker: {local_id}"
                        )

                    if global_id and global_id not in speaker_ids:
                        raise ValueError(
                            f"Unknown global speaker: {global_id}"
                        )

                    conn.execute("""
                        INSERT INTO transcript_words (
                            segment_id,
                            word_index,
                            word,
                            start_seconds,
                            end_seconds,
                            probability,
                            local_speaker_id,
                            global_speaker_id,
                            alignment_status,
                            alignment_score,
                            candidate_speakers_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        segment_id,
                        word.get("word_index", word_index),
                        word["word"],
                        word["start"],
                        word["end"],
                        word.get("probability"),
                        local_id,
                        global_id,
                        status,
                        word.get("alignment_score"),
                        json.dumps(
                            word.get("candidate_speakers", []),
                            ensure_ascii=False
                        ),
                    ))

                    word_count += 1
                    status_count[status] += 1

        # 7. Processing runs
        runs = [
            (
                "asr",
                asr.get("model"),
                "faster-whisper",
                {"total_files": asr["total_files"]},
                asr["total_files"],
                asr["successful"],
                asr["failed"],
            ),
            (
                "diarization",
                diar.get("model"),
                "pyannote",
                {},
                diar["total_files"],
                diar["successful"],
                diar["failed"],
            ),
            (
                "speaker_matching",
                mapping.get("model"),
                mapping.get("method"),
                {"threshold": mapping.get("threshold")},
                None, None, None,
            ),
            (
                "alignment",
                None,
                alignment.get("method"),
                alignment.get("thresholds", {}),
                alignment["total_files"],
                alignment["completed_files"],
                0,
            ),
        ]

        conn.executemany("""
            INSERT INTO processing_runs (
                stage,
                model,
                method,
                configuration_json,
                total_files,
                successful,
                failed
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [
            (
                stage, model, method,
                json.dumps(config, ensure_ascii=False),
                total, successful, failed
            )
            for stage, model, method, config,
                total, successful, failed in runs
        ])

        # 8. Validation
        expected = {
            "audio_files": 21,
            "local_speakers": 76,
            "speakers": 68,
            "speaker_memberships": 75,
            "transcript_words": 21068,
        }

        print("\n========== DATABASE VALIDATION ==========")

        for table, expected_count in expected.items():

            actual = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            print(f"{table}: {actual} / {expected_count}")

            if actual != expected_count:
                raise ValueError(
                    f"{table}: expected {expected_count}, got {actual}"
                )

        unmapped_count = conn.execute("""
            SELECT COUNT(*)
            FROM local_speakers ls
            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = ls.local_speaker_id
            WHERE sm.local_speaker_id IS NULL
        """).fetchone()[0]

        print("Unmapped local speakers:", unmapped_count)

        if unmapped_count != 1:
            raise ValueError(
                f"Expected 1 unmapped speaker, got {unmapped_count}"
            )

        foreign_errors = conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if foreign_errors:
            raise ValueError(f"Foreign key errors: {foreign_errors[:10]}")

        print("\nDiarization turns:", dict(turn_count))
        print("Word statuses:", dict(status_count))
        print("Foreign key violations: 0")

        conn.commit()

        print("\nETL COMPLETED SUCCESSFULLY")

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    run_etl()
