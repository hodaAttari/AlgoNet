
import json
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "audio_manifest.json"
)


def main():
    with MANIFEST_PATH.open(encoding="utf-8") as file:
        records = json.load(file)

    hash_groups = defaultdict(list)

    for record in records:
        if record["sha256"]:
            hash_groups[record["sha256"]].append(
                record["filename"]
            )

    duplicates = [
        files
        for files in hash_groups.values()
        if len(files) > 1
    ]

    failed = [
        record for record in records
        if record["status"] != "validated"
    ]

    print("========== VALIDATION REPORT ==========")
    print(f"Total files: {len(records)}")
    print(f"Failed files: {len(failed)}")
    print(f"Duplicate groups: {len(duplicates)}")

    if failed:
        print("\nFailed files:")
        for record in failed:
            print(record["filename"], record["error"])

    if duplicates:
        print("\nDuplicate files:")
        for group in duplicates:
            print(group)


if __name__ == "__main__":
    main()
