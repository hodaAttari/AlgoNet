
from pathlib import Path
import json
import subprocess

import soundfile as sf


# Change this only if your original audio folder has another name.
INPUT_DIR = Path("Audio")

OUTPUT_DIR = Path("data/processed/standardized")
MANIFEST_PATH = Path("reports/standardization_manifest.json")

TARGET_SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Audio input directory not found: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in INPUT_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )

    if not files:
        raise RuntimeError("No audio files found.")

    records = []
    failed = []

    for index, source in enumerate(files, start=1):
        relative_path = source.relative_to(INPUT_DIR)
        output_path = (OUTPUT_DIR / relative_path).with_suffix(".wav")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"[{index}/{len(files)}] Converting {source.name}")

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", str(source),
            "-map", "0:a:0",
            "-vn",
            "-ac", "1",
            "-ar", str(TARGET_SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(output_path),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                raise RuntimeError(result.stderr)

            info = sf.info(str(output_path))

            if (
                info.samplerate != TARGET_SAMPLE_RATE
                or info.channels != 1
                or info.subtype != "PCM_16"
            ):
                raise RuntimeError("Output format validation failed.")

            records.append({
                "source_file": str(relative_path),
                "output_file": str(output_path),
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "subtype": info.subtype,
                "duration_seconds": round(info.duration, 3),
                "frames": info.frames,
                "status": "success",
            })

        except Exception as error:
            failed.append({
                "file": str(source),
                "error": str(error),
            })
            print(f"FAILED: {source.name}: {error}")

    manifest = {
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "target_channels": 1,
        "target_subtype": "PCM_16",
        "total_files": len(files),
        "successful": len(records),
        "failed": len(failed),
        "records": records,
        "errors": failed,
    }

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n========== STANDARDIZATION REPORT ==========")
    print(f"Total files: {len(files)}")
    print(f"Successful: {len(records)}")
    print(f"Failed: {len(failed)}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
