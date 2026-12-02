from ..data.connection import get_connection
from ..data.repositories.audio_repository import AudioRepository


def get_audio_explorer_data(
    search=None,
    language=None,
    order_by="source_file",
    descending=False
):

    conn = get_connection()

    try:
        repository = AudioRepository(conn)

        summary = repository.get_summary()

        files = repository.list_files(
            search=search,
            language=language,
            order_by=order_by,
            descending=descending
        )

        return {
            "files": files,
            "languages": summary["languages"],
            "total_files": summary["total_files"],
        }

    finally:
        conn.close()


def get_audio_file_details(source_file):

    conn = get_connection()

    try:
        repository = AudioRepository(conn)

        audio_file = repository.get_file(source_file)

        if audio_file is None:
            return None

        speakers = repository.list_file_speakers(
            audio_file["id"]
        )

        return {
            "file": audio_file,
            "speakers": speakers,
        }

    finally:
        conn.close()
