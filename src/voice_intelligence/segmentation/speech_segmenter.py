
import json
from pathlib import Path

import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_MANIFEST = (
    PROJECT_ROOT / "reports" / "vad" / "vad_manifest.json"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "segments"

OUTPUT_MANIFEST = (
    PROJECT_ROOT / "reports" / "vad" / "segments_manifest.json"
)


def main():

    if not INPUT_MANIFEST.exists():
        raise FileNotFoundError(INPUT_MANIFEST)

    with INPUT_MANIFEST.open(encoding="utf-8") as file:
        manifest = json.load(file)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    errors = []

    for file_index, item in enumerate(
        manifest["records"], start=1
    ):

        source_path = PROJECT_ROOT / item["standardized_file"]
        source_name = Path(item["source_file"]).stem

        output_folder = OUTPUT_DIR / source_name
        output_folder.mkdir(parents=True, exist_ok=True)

        print(
            f"[{file_index}/{manifest['successful']}] "
            f"Segmenting {source_name}"
        )

        try:
            with sf.SoundFile(source_path) as audio:

                sample_rate = audio.samplerate
                total_frames = len(audio)

                for segment in item["speech_segments"]:

                    index = segment["segment_index"]

                    start_frame = round(
                        segment["start_seconds"] * sample_rate
                    )

                    end_frame = round(
                        segment["end_seconds"] * sample_rate
                    )

                    start_frame = max(0, start_frame)
                    end_frame = min(total_frames, end_frame)

                    if end_frame <= start_frame:
                        continue

                    audio.seek(start_frame)

                    samples = audio.read(
                        end_frame - start_frame,
                        dtype="float32",
                        always_2d=False,
                    )

                    if len(samples) == 0:
                        continue

                    segment_id = (
                        f"{source_name}_seg_{index:04d}"
                    )

                    output_path = (
                        output_folder / f"{segment_id}.wav"
                    )

                    sf.write(
                        output_path,
                        samples,
                        sample_rate,
                        subtype="PCM_16",
                    )

                    actual_start = start_frame / sample_rate
                    actual_end = end_frame / sample_rate

                    records.append({
                        "segment_id": segment_id,
                        "source_file": item["source_file"],
                        "standardized_file": item["standardized_file"],
                        "segment_file": output_path.relative_to(
                            PROJECT_ROOT
                        ).as_posix(),
                        "start_seconds": round(actual_start, 4),
                        "end_seconds": round(actual_end, 4),
                        "duration_seconds": round(
                            actual_end - actual_start, 4
                        ),
                        "sample_rate": sample_rate,
                        "channels": 1,
                    })

        except Exception as error:
            errors.append({
                "file": item["source_file"],
                "error": str(error),
            })

            print(f"FAILED: {error}")

    output = {
        "total_segments": len(records),
        "failed_files": len(errors),
        "segments": records,
        "errors": errors,
    }

    OUTPUT_MANIFEST.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_MANIFEST.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== SEGMENTATION REPORT ==========")
    print(f"Total segments: {len(records)}")
    print(f"Failed files: {len(errors)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Manifest: {OUTPUT_MANIFEST}")


if __name__ == "__main__":
    main()
