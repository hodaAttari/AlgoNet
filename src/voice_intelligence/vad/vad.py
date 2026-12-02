
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from silero_vad import load_silero_vad, get_speech_timestamps


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_MANIFEST = (
    PROJECT_ROOT / "reports" / "standardization_manifest.json"
)

OUTPUT_MANIFEST = (
    PROJECT_ROOT / "reports" / "vad" / "vad_manifest.json"
)

SAMPLE_RATE = 16000

VAD_CONFIG = {
    "threshold": 0.5,
    "min_speech_duration_ms": 250,
    "min_silence_duration_ms": 300,
    "speech_pad_ms": 150,
}


def load_manifest():
    with INPUT_MANIFEST.open(encoding="utf-8") as file:
        return json.load(file)


def run_vad(audio_path: Path, model):
    """Detect speech intervals in a standardized WAV file."""

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=False,
    )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz, got {sample_rate}"
        )

    if audio.ndim != 1:
        raise ValueError("Expected mono audio.")

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    audio_tensor = torch.from_numpy(
        np.ascontiguousarray(audio)
    )

    timestamps = get_speech_timestamps(
        audio_tensor,
        model,
        sampling_rate=SAMPLE_RATE,
        threshold=VAD_CONFIG["threshold"],
        min_speech_duration_ms=VAD_CONFIG[
            "min_speech_duration_ms"
        ],
        min_silence_duration_ms=VAD_CONFIG[
            "min_silence_duration_ms"
        ],
        speech_pad_ms=VAD_CONFIG["speech_pad_ms"],
        return_seconds=True,
        time_resolution=3,
    )

    segments = []

    for index, timestamp in enumerate(timestamps, start=1):
        start = float(timestamp["start"])
        end = float(timestamp["end"])

        if end <= start:
            continue

        segments.append({
            "segment_index": index,
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "duration_seconds": round(end - start, 3),
        })

    return {
        "duration_seconds": round(len(audio) / SAMPLE_RATE, 3),
        "speech_segments": segments,
        "speech_segment_count": len(segments),
        "total_speech_seconds": round(
            sum(s["duration_seconds"] for s in segments),
            3,
        ),
    }


def main():

    torch.set_num_threads(1)

    if not INPUT_MANIFEST.exists():
        raise FileNotFoundError(INPUT_MANIFEST)

    manifest = load_manifest()

    if manifest["successful"] == 0:
        raise RuntimeError("No standardized files available.")

    print("Loading Silero VAD model...")
    model = load_silero_vad()
    model.eval()

    records = []
    errors = []

    for index, item in enumerate(manifest["records"], start=1):

        audio_path = PROJECT_ROOT / item["output_file"]

        print(
            f"[{index}/{manifest['successful']}] "
            f"Detecting speech: {audio_path.name}"
        )

        try:
            result = run_vad(audio_path, model)

            records.append({
                "source_file": item["source_file"],
                "standardized_file": item["output_file"],
                **result,
                "status": "success",
            })

            print(
                f"  Speech segments: "
                f"{result['speech_segment_count']}"
            )

        except Exception as error:
            errors.append({
                "file": item["output_file"],
                "error": str(error),
            })

            print(f"  FAILED: {error}")

    OUTPUT_MANIFEST.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "sample_rate": SAMPLE_RATE,
        "vad_model": "Silero VAD",
        "configuration": VAD_CONFIG,
        "total_files": len(manifest["records"]),
        "successful": len(records),
        "failed": len(errors),
        "records": records,
        "errors": errors,
    }

    OUTPUT_MANIFEST.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_segments = sum(
        record["speech_segment_count"]
        for record in records
    )

    total_speech = sum(
        record["total_speech_seconds"]
        for record in records
    )

    print("\n========== VAD REPORT ==========")
    print(f"Files processed: {len(records)}")
    print(f"Failed files: {len(errors)}")
    print(f"Total speech segments: {total_segments}")
    print(f"Total speech duration: {total_speech:.2f} seconds")
    print(f"Manifest: {OUTPUT_MANIFEST}")


if __name__ == "__main__":
    main()
