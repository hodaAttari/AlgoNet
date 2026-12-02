
import csv
import hashlib
import json
from pathlib import Path

from mutagen import File as MutagenFile


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

AUDIO_DIR = PROJECT_ROOT / "Audio"
OUTPUT_DIR = PROJECT_ROOT / "data" / "manifests"


def calculate_sha256(file_path: Path) -> str:
    """Calculate SHA256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def inspect_audio(file_path: Path) -> dict:
    """Extract metadata from an audio file."""

    result = {
        "filename": file_path.name,
        "extension": file_path.suffix.lower(),
        "file_size_bytes": file_path.stat().st_size,
        "duration_seconds": None,
        "sample_rate": None,
        "channels": None,
        "bitrate_kbps": None,
        "sha256": None,
        "status": "failed",
        "error": None,
    }

    try:
        audio = MutagenFile(file_path)

        if audio is None or audio.info is None:
            raise ValueError("Unsupported or unreadable audio file")

        info = audio.info

        result.update({
            "duration_seconds": round(info.length, 3),
            "sample_rate": getattr(info, "sample_rate", None),
            "channels": getattr(info, "channels", None),
            "bitrate_kbps": (
                round(info.bitrate / 1000, 2)
                if getattr(info, "bitrate", None)
                else None
            ),
            "sha256": calculate_sha256(file_path),
            "status": "validated",
        })

    except Exception as error:
        result["error"] = str(error)

    return result


def generate_inventory() -> list[dict]:
    """Scan audio directory and generate dataset inventory."""

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio directory not found: {AUDIO_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        file for file in AUDIO_DIR.iterdir()
        if file.is_file()
    )

    results = []

    for index, file_path in enumerate(audio_files, start=1):
        print(f"[{index}/{len(audio_files)}] Processing {file_path.name}")

        metadata = inspect_audio(file_path)
        results.append(metadata)

    return results


def save_results(results: list[dict]) -> None:
    """Save inventory as JSON and CSV."""

    json_path = OUTPUT_DIR / "audio_manifest.json"
    csv_path = OUTPUT_DIR / "audio_manifest.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nInventory saved successfully!")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


def main():
    results = generate_inventory()

    save_results(results)

    successful = sum(
        item["status"] == "validated"
        for item in results
    )

    print("\n========== SUMMARY ==========")
    print(f"Total files: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")


if __name__ == "__main__":
    main()
