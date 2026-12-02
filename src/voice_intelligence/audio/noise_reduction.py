
import subprocess
from pathlib import Path

import noisereduce as nr
import soundfile as sf
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = PROJECT_ROOT / "data" / "segments"

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "denoised_samples"
)

SAMPLE_FILES = [
    "8/8_seg_0008.wav",
    "5/5_seg_0008.wav",
    "18/18_seg_0009.wav",
]

FFMPEG_FILTER = "afftdn=nr=10:nf=-40"

NOISEREDUCE_CONFIG = {
    "stationary": False,
    "prop_decrease": 0.75,
}


def reduce_with_ffmpeg(source: Path, destination: Path):
    """Apply FFT-based noise reduction."""

    destination.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(source),
        "-af", FFMPEG_FILTER,
        "-c:a", "pcm_s16le",
        str(destination),
    ]

    subprocess.run(command, check=True)


def reduce_with_noisereduce(
    source: Path,
    destination: Path,
):
    """Apply spectral gating noise reduction."""

    destination.parent.mkdir(parents=True, exist_ok=True)

    audio, sample_rate = sf.read(
        source,
        dtype="float32",
    )

    reduced_audio = nr.reduce_noise(
        y=audio,
        sr=sample_rate,
        **NOISEREDUCE_CONFIG,
    )

    reduced_audio = np.clip(
        reduced_audio, -1.0, 1.0
    )

    sf.write(
        destination,
        reduced_audio,
        sample_rate,
        subtype="PCM_16",
    )


def main():

    for relative_path in SAMPLE_FILES:

        source = INPUT_DIR / relative_path

        ffmpeg_output = (
            OUTPUT_DIR / "ffmpeg" / relative_path
        )

        noisereduce_output = (
            OUTPUT_DIR / "noisereduce" / relative_path
        )

        reduce_with_ffmpeg(
            source,
            ffmpeg_output,
        )

        reduce_with_noisereduce(
            source,
            noisereduce_output,
        )

        print(f"Processed: {source.name}")

    print("\nNoise reduction experiment completed.")
    print(f"Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
