
from ..data.connection import get_connection
from ..data.repositories.analytics_repository import AnalyticsRepository


def get_temporal_analytics_data():

    repository = AnalyticsRepository()
    temporal = repository.load_json("temporal")

    required = [
        "summary",
        "file_timeline",
        "speaker_timeline",
        "speaker_turn_statistics",
        "speaker_transitions",
    ]

    missing = [key for key in required if key not in temporal]

    if missing:
        raise ValueError(
            f"Missing temporal analytics keys: {missing}"
        )

    # Read-only query: retrieve existing exclusive turns.
    conn = get_connection()

    try:
        cursor = conn.execute("""
            SELECT
                af.source_file,
                dt.local_speaker_id,
                sm.global_speaker_id,
                dt.start_seconds,
                dt.end_seconds,
                dt.duration_seconds
            FROM diarization_turns dt
            JOIN audio_files af
                ON af.id = dt.audio_file_id
            LEFT JOIN speaker_memberships sm
                ON sm.local_speaker_id = dt.local_speaker_id
                AND sm.audio_file_id = dt.audio_file_id
            WHERE dt.turn_type = 'exclusive'
            ORDER BY af.source_file, dt.start_seconds
        """)

        columns = [item[0] for item in cursor.description]

        turns = [
            dict(zip(columns, row))
            for row in cursor.fetchall()
        ]

    finally:
        conn.close()

    return {
        "summary": temporal["summary"],
        "file_timeline": temporal["file_timeline"],
        "speaker_timeline": temporal["speaker_timeline"],
        "speaker_turn_statistics": temporal[
            "speaker_turn_statistics"
        ],
        "speaker_transitions": temporal[
            "speaker_transitions"
        ],
        "turn_durations": turns,
    }
