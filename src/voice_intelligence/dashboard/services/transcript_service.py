
from ..data.connection import get_connection

from ..data.repositories.audio_repository import AudioRepository
from ..data.repositories.transcript_repository import TranscriptRepository


def _parse_speaker_filter(value):

    if not value:
        return None, None

    speaker_type, separator, speaker_id = value.partition("|")

    if not separator or speaker_type not in ("local", "global"):
        raise ValueError("Invalid speaker filter")

    return speaker_type, speaker_id


def get_transcript_filter_options():

    conn = get_connection()

    try:
        audio = AudioRepository(conn)
        transcript = TranscriptRepository(conn)

        summary = transcript.get_alignment_summary()

        return {
            "files": audio.list_files(order_by="source_file"),
            "speakers": transcript.list_speaker_options(),
            "alignment_statuses": [
                item["alignment_status"]
                for item in summary["statuses"]
            ],
            "summary": summary,
        }

    finally:
        conn.close()


def get_transcript_explorer_data(
    source_file=None,
    search=None,
    speaker_filter=None,
    alignment_status=None,
    limit=500,
    offset=0,
):

    conn = get_connection()

    try:
        audio = AudioRepository(conn)
        transcript = TranscriptRepository(conn)

        audio_file_id = None

        if source_file:
            audio_file = audio.get_file(source_file)

            if audio_file is None:
                raise ValueError(
                    f"Audio file not found: {source_file}"
                )

            audio_file_id = audio_file["id"]

        speaker_type, speaker_id = _parse_speaker_filter(
            speaker_filter
        )

        filters = {
            "audio_file_id": audio_file_id,
            "search": search,
            "speaker_id": speaker_id,
            "speaker_type": speaker_type,
            "alignment_status": alignment_status,
        }

        total_count = transcript.count_filtered_segments(
            **filters
        )

        segments = transcript.list_segments(
            **filters,
            limit=limit,
            offset=offset,
        )

        return {
            "segments": segments,
            "total_count": total_count,
            "loaded_count": len(segments),
        }

    finally:
        conn.close()


def get_transcript_segment_details(
    segment_id,
    speaker_filter=None,
    alignment_status=None,
):

    conn = get_connection()

    try:
        transcript = TranscriptRepository(conn)

        segment = transcript.get_segment(segment_id)

        if segment is None:
            return None

        speaker_type, speaker_id = _parse_speaker_filter(
            speaker_filter
        )

        words = transcript.get_words(
            segment_id,
            speaker_id=speaker_id,
            speaker_type=speaker_type,
            alignment_status=alignment_status,
        )

        return {
            "segment": segment,
            "words": words,
        }

    finally:
        conn.close()
