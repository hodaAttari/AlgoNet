
import json
from pathlib import Path

import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_PATH = (
    PROJECT_ROOT / "reports" / "vad" / "segments_manifest.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "reports" / "vad" / "validation_report.json"
)


def main():
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    errors = []
    seen_ids = set()
    source_durations = {}

    for segment in manifest["segments"]:

        segment_id = segment["segment_id"]
        path = PROJECT_ROOT / segment["segment_file"]

        try:
            if segment_id in seen_ids:
                raise ValueError("Duplicate segment ID")

            seen_ids.add(segment_id)

            if not path.exists():
                raise FileNotFoundError(path)

            info = sf.info(str(path))

            if info.samplerate != 16000:
                raise ValueError("Invalid sample rate")

            if info.channels != 1:
                raise ValueError("Invalid channel count")

            if info.subtype != "PCM_16":
                raise ValueError("Invalid audio encoding")

            if info.frames <= 0:
                raise ValueError("Empty audio segment")

            start = segment["start_seconds"]
            end = segment["end_seconds"]

            source = segment["standardized_file"]

            if source not in source_durations:
                source_durations[source] = sf.info(
                    str(PROJECT_ROOT / source)
                ).duration

            if not 0 <= start < end <= source_durations[source] + 0.001:
                raise ValueError("Invalid timestamps")

            if abs(info.duration - (end - start)) > 0.002:
                raise ValueError("Duration mismatch")

        except Exception as error:
            errors.append({
                "segment_id": segment_id,
                "error": str(error),
            })

    total = len(manifest["segments"])

    report = {
        "total_segments": total,
        "valid_segments": total - len(errors),
        "invalid_segments": len(errors),
        "errors": errors,
    }

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("========== VALIDATION REPORT ==========")
    print(f"Total segments: {total}")
    print(f"Valid segments: {total - len(errors)}")
    print(f"Invalid segments: {len(errors)}")

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

