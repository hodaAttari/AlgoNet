from ..data.connection import get_connection

from ..data.repositories import (
    AudioRepository,
    SpeakerRepository,
    TranscriptRepository,
    ProcessingRepository,
)


def get_overview_data():

    conn = get_connection()

    try:
        audio = AudioRepository(conn)
        speakers = SpeakerRepository(conn)
        transcript = TranscriptRepository(conn)
        processing = ProcessingRepository(conn)

        audio_summary = audio.get_summary()
        global_speakers = speakers.list_global_speakers()
        local_speakers = speakers.list_local_speakers()
        alignment = transcript.get_alignment_summary()

        top_speakers = sorted(
            global_speakers,
            key=lambda x: x["total_words"] or 0,
            reverse=True
        )[:10]

        return {
            "audio": audio_summary,
            "global_speakers": global_speakers,
            "local_speakers": local_speakers,
            "top_speakers": top_speakers,
            "alignment": alignment,
            "processing_runs": processing.list_runs(),
            "unmapped_count": len(
                speakers.get_unmapped_local_speakers()
            ),
        }

    finally:
        conn.close()
