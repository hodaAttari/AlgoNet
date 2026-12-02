
import argparse
import json
import os
import time
from pathlib import Path

import soundfile as sf
import torch

from pyannote.audio import Pipeline


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_MANIFEST = (
    PROJECT_ROOT
    / "reports"
    / "standardization_manifest.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "diarization"

MODEL_ID = "pyannote/speaker-diarization-community-1"

SAMPLE_RATE = 16000


# ============================================================
# JSON UTILITIES
# ============================================================

def save_json_atomic(data, output_path):
    """
    Save JSON atomically to avoid corrupted checkpoints.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temp_path.replace(output_path)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_pipeline():

    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is not configured."
        )

    print("Loading speaker diarization model...")

    pipeline = Pipeline.from_pretrained(
        MODEL_ID,
        token=token,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pipeline.to(device)

    print(f"Model: {MODEL_ID}")
    print(f"Device: {device}")

    return pipeline


# ============================================================
# ANNOTATION SERIALIZATION
# ============================================================

def serialize_annotation(annotation, source_file):

    records = []

    file_id = Path(source_file).stem

    for turn, _, speaker in annotation.itertracks(
        yield_label=True
    ):

        start = round(float(turn.start), 3)
        end = round(float(turn.end), 3)

        if end <= start:
            continue

        records.append({
            "source_file": source_file,

            "speaker_label": str(speaker),

            "local_speaker_id": (
                f"{file_id}_{speaker}"
            ),

            "start_seconds": start,

            "end_seconds": end,

            "duration_seconds": round(
                end - start,
                3,
            ),
        })

    return sorted(
        records,
        key=lambda item: (
            item["start_seconds"],
            item["end_seconds"],
        ),
    )


# ============================================================
# SINGLE FILE DIARIZATION
# ============================================================

def diarize_file(item, pipeline):

    source_file = item["source_file"]

    audio_relative_path = Path(item["output_file"].replace("\\", "/"))
    audio_path = PROJECT_ROOT / audio_relative_path

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz, got {sample_rate} Hz."
        )

    if audio.shape[1] != 1:
        raise ValueError(
            "Expected mono audio."
        )

    waveform = torch.from_numpy(
        audio.T.copy()
    )

    started_at = time.perf_counter()

    output = pipeline({
        "waveform": waveform,
        "sample_rate": sample_rate,
    })

    elapsed = time.perf_counter() - started_at

    # Standard diarization output
    turns = serialize_annotation(
        output.speaker_diarization,
        source_file,
    )

    # Exclusive diarization output
    exclusive_turns = serialize_annotation(
        output.exclusive_speaker_diarization,
        source_file,
    )

    speakers = sorted({
        turn["local_speaker_id"]
        for turn in turns
    })

    return {
        "source_file": source_file,

        "standardized_file": item["output_file"],

        "duration_seconds": round(
            len(audio) / sample_rate,
            3,
        ),

        "speaker_count": len(speakers),

        "speakers": speakers,

        "turn_count": len(turns),

        "exclusive_turn_count": len(exclusive_turns),

        "processing_seconds": round(
            elapsed,
            3,
        ),

        "speaker_turns": turns,

        "exclusive_speaker_turns": exclusive_turns,
    }


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def build_checkpoint(records, errors, total_files):

    return {
        "model": MODEL_ID,

        "total_files": total_files,

        "successful": len(records),

        "failed": len(errors),

        "remaining": (
            total_files - len(records) - len(errors)
        ),

        "records": records,

        "errors": errors,
    }


def load_checkpoint(output_path, items):

    if not output_path.exists():
        return [], []

    previous = load_json(output_path)

    if previous.get("model") != MODEL_ID:
        raise ValueError(
            "Checkpoint model does not match current model."
        )

    valid_files = {
        item["source_file"]
        for item in items
    }

    records = [
        record
        for record in previous.get("records", [])
        if record["source_file"] in valid_files
    ]

    errors = [
        error
        for error in previous.get("errors", [])
        if error["source_file"] in valid_files
    ]

    return records, errors


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Speaker diarization using Pyannote."
    )

    parser.add_argument(
        "--file",
        default=None,
        help="Process only one source file.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume processing from an existing checkpoint.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Load input manifest
    # --------------------------------------------------------

    if not INPUT_MANIFEST.exists():
        raise FileNotFoundError(
            f"Input manifest not found: {INPUT_MANIFEST}"
        )

    manifest = load_json(INPUT_MANIFEST)

    items = manifest["records"]

    # --------------------------------------------------------
    # Optional single-file filtering
    # --------------------------------------------------------

    if args.file:

        items = [
            item
            for item in items
            if item["source_file"] == args.file
        ]

        output_path = (
            OUTPUT_DIR
            / f"test_{Path(args.file).stem}.json"
        )

    else:

        output_path = (
            OUTPUT_DIR
            / "diarization_manifest.json"
        )

    if not items:
        raise RuntimeError(
            "No matching input files found."
        )

    # --------------------------------------------------------
    # Load previous checkpoint if requested
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []
    errors = []

    if args.resume:

        records, errors = load_checkpoint(
            output_path,
            items,
        )

        completed_files = {
            record["source_file"]
            for record in records
        }

        pending_items = [
            item
            for item in items
            if item["source_file"] not in completed_files
        ]

        print("\n========== RESUME ==========")

        print(f"Previously successful: {len(records)}")

        print(f"Previous errors: {len(errors)}")

        print(f"Remaining files: {len(pending_items)}")

    else:

        pending_items = items

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    pipeline = load_pipeline()

    # --------------------------------------------------------
    # Process files
    # --------------------------------------------------------

    for index, item in enumerate(
        pending_items,
        start=1,
    ):

        source_file = item["source_file"]

        print(
            f"\n[{index}/{len(pending_items)}] "
            f"Diarizing {source_file}"
        )

        # Remove an old error before retrying this file
        errors = [
            error
            for error in errors
            if error["source_file"] != source_file
        ]

        try:

            result = diarize_file(
                item,
                pipeline,
            )

            records.append(result)

            print(
                f"  Speakers: {result['speaker_count']}"
            )

            print(
                f"  Turns: {result['turn_count']}"
            )

            print(
                f"  Processing time: "
                f"{result['processing_seconds']}s"
            )

        except Exception as error:

            errors.append({
                "source_file": source_file,
                "error": str(error),
            })

            print(f"  FAILED: {error}")

        # ----------------------------------------------------
        # Save checkpoint after every processed file
        # ----------------------------------------------------

        checkpoint = build_checkpoint(
            records,
            errors,
            len(items),
        )

        save_json_atomic(
            checkpoint,
            output_path,
        )

        print(
            f"  Checkpoint saved: {output_path}"
        )

    # --------------------------------------------------------
    # Sort records according to original manifest order
    # --------------------------------------------------------

    file_order = {
        item["source_file"]: index
        for index, item in enumerate(items)
    }

    records.sort(
        key=lambda record: file_order[
            record["source_file"]
        ]
    )

    errors.sort(
        key=lambda error: file_order[
            error["source_file"]
        ]
    )

    # --------------------------------------------------------
    # Save final report
    # --------------------------------------------------------

    final_output = build_checkpoint(
        records,
        errors,
        len(items),
    )

    save_json_atomic(
        final_output,
        output_path,
    )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    print("\n========== DIARIZATION REPORT ==========")

    print(f"Total files: {len(items)}")

    print(f"Successful: {len(records)}")

    print(f"Failed: {len(errors)}")

    print(
        "Total local speakers:",
        sum(
            record["speaker_count"]
            for record in records
        ),
    )

    print(
        "Total speaker turns:",
        sum(
            record["turn_count"]
            for record in records
        ),
    )

    print(
        "Total exclusive turns:",
        sum(
            record["exclusive_turn_count"]
            for record in records
        ),
    )

    print(
        f"Manifest: {output_path}"
    )

    if errors:

        print("\nFailed files:")

        for error in errors:
            print(
                f"  {error['source_file']}: "
                f"{error['error']}"
            )

        raise SystemExit(1)


if __name__ == "__main__":
    main()
