from ..data.repositories.analytics_repository import AnalyticsRepository


def get_speaker_network_data():

    repository = AnalyticsRepository()
    data = repository.load_json("cross_file")

    required = [
        "summary",
        "cross_file_speakers",
        "speaker_file_presence",
        "shared_file_pairs",
        "file_distribution",
    ]

    missing = [key for key in required if key not in data]

    if missing:
        raise ValueError(
            f"Missing analytics fields: {missing}"
        )

    return {
        "summary": data["summary"],
        "cross_file_speakers": data["cross_file_speakers"],
        "speaker_file_presence": data["speaker_file_presence"],
        "shared_file_pairs": data["shared_file_pairs"],
        "file_distribution": data["file_distribution"],
    }


def get_speaker_memberships(data, speaker_id):

    memberships = [
        item
        for item in data["speaker_file_presence"]
        if item["global_speaker_id"] == speaker_id
    ]

    return sorted(
        memberships,
        key=lambda item: item["source_file"]
    )
