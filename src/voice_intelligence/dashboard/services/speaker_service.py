
from ..data.connection import get_connection
from ..data.repositories.speaker_repository import SpeakerRepository


def get_speaker_explorer_data():

    conn = get_connection()

    try:
        repo = SpeakerRepository(conn)

        global_speakers = repo.list_global_speakers()
        local_speakers = repo.list_local_speakers()
        unmapped = repo.get_unmapped_local_speakers()

        mapped = [
            item for item in local_speakers
            if item["global_speaker_id"] is not None
        ]

        summary = {
            "global_speakers": len(global_speakers),
            "local_speakers": len(local_speakers),
            "memberships": len(mapped),
            "unmapped_speakers": len(unmapped),
            "cross_file_speakers": sum(
                1 for item in global_speakers
                if item["file_count"] > 1
            ),
        }

        return {
            "summary": summary,
            "global_speakers": global_speakers,
            "local_speakers": local_speakers,
            "unmapped_speakers": unmapped,
        }

    finally:
        conn.close()


def get_global_speaker_details(speaker_id):

    conn = get_connection()

    try:
        repo = SpeakerRepository(conn)

        speaker = next(
            (
                item for item in repo.list_global_speakers(
                    search=speaker_id
                )
                if item["global_speaker_id"] == speaker_id
            ),
            None
        )

        if speaker is None:
            return None

        memberships = repo.get_memberships(speaker_id)

        local_speakers = repo.list_local_speakers()

        local_map = {
            item["local_speaker_id"]: item
            for item in local_speakers
        }

        details = []

        for membership in memberships:

            local = local_map.get(
                membership["local_speaker_id"], {}
            )

            details.append({
                **membership,
                "speaker_label": local.get("speaker_label"),
                "regular_turn_count": local.get(
                    "regular_turn_count", 0
                ),
                "exclusive_turn_count": local.get(
                    "exclusive_turn_count", 0
                ),
            })

        return {
            "speaker": speaker,
            "memberships": details,
        }

    finally:
        conn.close()
