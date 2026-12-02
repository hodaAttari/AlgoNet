
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from speechbrain.inference.speaker import EncoderClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_MANIFEST = (
    PROJECT_ROOT
    / "reports"
    / "diarization"
    / "diarization_manifest.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "speaker_matching"

MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"

SAMPLE_RATE = 16000
TARGET_CHUNK_SECONDS = 5.0
MIN_CHUNK_SECONDS = 2.5


def load_model(device):
    print("Loading ECAPA-TDNN model...")

    classifier = EncoderClassifier.from_hparams(
        source=MODEL_ID,
        savedir="/content/pretrained_models/ecapa",
        run_opts={"device": str(device)},
    )

    print(f"Model: {MODEL_ID}")
    print(f"Device: {device}")

    return classifier


def save_json_atomic(data, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary_path.replace(output_path)


def resolve_audio_path(relative_path):
    normalized = str(relative_path).replace("\\", "/")

    audio_path = PROJECT_ROOT / normalized

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Standardized audio not found: {audio_path}"
        )

    return audio_path


def load_audio(audio_path):
    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz, got {sample_rate} Hz."
        )

    # Convert stereo to mono if necessary.
    audio = np.mean(audio, axis=1)

    return audio.astype(np.float32)


def collect_speaker_turns(record):
    # Prefer exclusive turns to reduce speaker overlap.
    turns = record.get("exclusive_speaker_turns") or []

    if not turns:
        turns = record.get("speaker_turns", [])

    grouped = {}

    for turn in turns:
        speaker_id = turn.get("local_speaker_id")

        if not speaker_id:
            continue

        start = float(turn["start_seconds"])
        end = float(turn["end_seconds"])

        if end <= start:
            continue

        grouped.setdefault(speaker_id, []).append(turn)

    return grouped


def create_speaker_chunks(audio, turns):
    """
    Concatenate speech turns belonging to one speaker
    and divide them into fixed-duration chunks.
    """

    speech_parts = []

    for turn in turns:
        start = float(turn["start_seconds"])
        end = float(turn["end_seconds"])

        start_sample = max(
            0,
            int(start * SAMPLE_RATE),
        )

        end_sample = min(
            len(audio),
            int(end * SAMPLE_RATE),
        )

        if end_sample <= start_sample:
            continue

        speech = audio[start_sample:end_sample]

        if len(speech) > 0:
            speech_parts.append(speech)

    if not speech_parts:
        return []

    # Concatenate only speech assigned to this speaker.
    combined_audio = np.concatenate(speech_parts)

    chunk_size = int(
        TARGET_CHUNK_SECONDS * SAMPLE_RATE
    )

    min_chunk_size = int(
        MIN_CHUNK_SECONDS * SAMPLE_RATE
    )

    chunks = []

    for start in range(0, len(combined_audio), chunk_size):
        chunk = combined_audio[
            start:start + chunk_size
        ]

        if len(chunk) < min_chunk_size:
            continue

        chunks.append(chunk)

    return chunks


def normalize_embedding(embedding):
    norm = np.linalg.norm(embedding)

    if norm < 1e-12:
        raise ValueError("Invalid zero-norm embedding.")

    return embedding / norm


def extract_embedding(classifier, chunk, device):
    waveform = torch.from_numpy(
        chunk.copy()
    ).unsqueeze(0).to(device)

    with torch.inference_mode():
        embedding = classifier.encode_batch(waveform)

    embedding = embedding.squeeze().detach().cpu().numpy()

    if embedding.ndim != 1:
        raise ValueError(
            f"Unexpected embedding shape: {embedding.shape}"
        )

    if not np.all(np.isfinite(embedding)):
        raise ValueError("Embedding contains invalid values.")

    return normalize_embedding(embedding.astype(np.float32))


def process_file(item, classifier, device):
    source_file = item["source_file"]

    audio_path = resolve_audio_path(
        item["standardized_file"]
    )

    audio = load_audio(audio_path)

    grouped_turns = collect_speaker_turns(item)

    speaker_results = []

    for speaker_id, turns in grouped_turns.items():

        chunks = create_speaker_chunks(
            audio,
            turns,
        )

        if not chunks:
            print(
                f"  Skipping {speaker_id}: "
                "not enough speech."
            )
            continue

        embeddings = []

        for chunk in chunks:
            embedding = extract_embedding(
                classifier,
                chunk,
                device,
            )

            embeddings.append(embedding)

        # Average normalized embeddings.
        mean_embedding = np.mean(
            embeddings,
            axis=0,
        )

        final_embedding = normalize_embedding(
            mean_embedding
        )

        speaker_results.append({
            "local_speaker_id": speaker_id,
            "speaker_label": turns[0]["speaker_label"],
            "embedding": [
                round(float(value), 8)
                for value in final_embedding
            ],
            "embedding_dimension": len(final_embedding),
            "embedding_count": len(embeddings),
            "source_turn_count": len(turns),
            "speech_seconds_used": round(
                sum(len(chunk) for chunk in chunks)
                / SAMPLE_RATE,
                3,
            ),
            "chunk_durations_seconds": [
                round(len(chunk) / SAMPLE_RATE, 3)
                for chunk in chunks
            ],
        })

    return {
        "source_file": source_file,
        "standardized_file": item["standardized_file"],
        "duration_seconds": item["duration_seconds"],
        "speaker_count": len(speaker_results),
        "speakers": speaker_results,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file",
        default=None,
        help="Process only one source file.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoint.",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.file:
        output_path = (
            OUTPUT_DIR
            / f"test_{Path(args.file).stem}_embeddings.json"
        )
    else:
        output_path = (
            OUTPUT_DIR / "speaker_embeddings.json"
        )

    manifest = json.loads(
        INPUT_MANIFEST.read_text(encoding="utf-8")
    )

    items = manifest["records"]

    if args.file:
        items = [
            item for item in items
            if item["source_file"] == args.file
        ]

    if not items:
        raise RuntimeError("No matching input files.")

    records = []
    errors = []

    if args.resume and output_path.exists():
        previous = json.loads(
            output_path.read_text(encoding="utf-8")
        )

        records = previous.get("records", [])
        errors = previous.get("errors", [])

        print(
            f"Resuming: {len(records)} files already completed."
        )

    completed_files = {
        record["source_file"]
        for record in records
    }

    pending_items = [
        item for item in items
        if item["source_file"] not in completed_files
    ]

    print(f"Total files: {len(items)}")
    print(f"Pending files: {len(pending_items)}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    classifier = load_model(device)

    for index, item in enumerate(pending_items, start=1):

        source_file = item["source_file"]

        print(
            f"\n[{index}/{len(pending_items)}] "
            f"Extracting embeddings: {source_file}"
        )

        started_at = time.perf_counter()

        errors = [
            error for error in errors
            if error["source_file"] != source_file
        ]

        try:
            result = process_file(
                item,
                classifier,
                device,
            )

            result["processing_seconds"] = round(
                time.perf_counter() - started_at,
                3,
            )

            records.append(result)

            print(
                f"  Speakers: {result['speaker_count']}"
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

        records.sort(
            key=lambda record: record["source_file"]
        )

        checkpoint = {
            "model": MODEL_ID,
            "sample_rate": SAMPLE_RATE,
            "embedding_dimension": 192,
            "target_chunk_seconds": TARGET_CHUNK_SECONDS,
            "minimum_chunk_seconds": MIN_CHUNK_SECONDS,
            "total_files": len(items),
            "successful_files": len(records),
            "failed_files": len(errors),
            "total_speakers": sum(
                record["speaker_count"]
                for record in records
            ),
            "records": records,
            "errors": errors,
        }

        save_json_atomic(
            checkpoint,
            output_path,
        )

        print(f"  Checkpoint saved: {output_path}")

    print("\n========== EMBEDDING REPORT ==========")
    print(f"Total files: {len(items)}")
    print(f"Successful: {len(records)}")
    print(f"Failed: {len(errors)}")

    print(
        "Total speakers:",
        sum(record["speaker_count"] for record in records),
    )

    print(f"Manifest: {output_path}")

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
