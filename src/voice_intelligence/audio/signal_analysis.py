
import csv
import json
import shutil
import subprocess
import tempfile

from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.signal import spectrogram


PROJECT_ROOT = Path(__file__).resolve().parents[3]

AUDIO_DIR = PROJECT_ROOT / "Audio"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "audio_manifest.json"

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

SILENCE_THRESHOLD_DB = -40
FRAME_DURATION_MS = 30
MIN_SILENCE_DURATION = 0.3
PLOT_DURATION_SECONDS = 30


def get_representative_files(manifest):
    """Select shortest, median and longest audio files."""

    valid = [
        item for item in manifest
        if item["status"] == "validated"
        and item["duration_seconds"] is not None
    ]

    valid.sort(key=lambda item: item["duration_seconds"])

    if not valid:
        return set()

    indexes = {
        0,
        len(valid) // 2,
        len(valid) - 1,
    }

    return {valid[index]["filename"] for index in indexes}


def decode_audio(source: Path, destination: Path):
    """Decode audio to temporary float32 WAV using FFmpeg."""

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(source),
        "-map", "0:a:0",
        "-vn",
        "-c:a", "pcm_f32le",
        str(destination),
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )


def build_silence_intervals(flags, duration):
    """Convert consecutive silent frames into time intervals."""

    frame_seconds = FRAME_DURATION_MS / 1000

    intervals = []
    start = None

    for index, is_silent in enumerate(flags):

        current_time = index * frame_seconds

        if is_silent and start is None:
            start = current_time

        elif not is_silent and start is not None:
            end = current_time

            if end - start >= MIN_SILENCE_DURATION:
                intervals.append({
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "duration": round(end - start, 3),
                })

            start = None

    if start is not None:
        end = min(len(flags) * frame_seconds, duration)

        if end - start >= MIN_SILENCE_DURATION:
            intervals.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
            })

    return intervals


def analyze_audio(file_path, collect_plot=False):
    """Calculate signal quality metrics using chunk processing."""

    total_squared = 0.0
    total_samples = 0
    peak_amplitude = 0.0
    near_full_scale_samples = 0

    silence_flags = []
    plot_chunks = []

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_wav = Path(temp_dir) / "decoded.wav"

        decode_audio(file_path, temp_wav)

        with sf.SoundFile(temp_wav) as audio:

            sample_rate = audio.samplerate
            channels = audio.channels
            duration = audio.frames / sample_rate

            frame_size = max(
                1,
                round(sample_rate * FRAME_DURATION_MS / 1000)
            )

            block_size = frame_size * 100
            plot_limit = int(sample_rate * PLOT_DURATION_SECONDS)

            while True:

                block = audio.read(
                    block_size,
                    dtype="float32",
                    always_2d=True,
                )

                if len(block) == 0:
                    break

                total_squared += float(np.sum(block ** 2))
                total_samples += block.size

                block_peak = float(np.max(np.abs(block)))
                peak_amplitude = max(peak_amplitude, block_peak)

                near_full_scale_samples += int(np.count_nonzero(np.abs(block) >= 0.999))

                # Calculate RMS for 30ms frames
                usable = (len(block) // frame_size) * frame_size

                if usable > 0:

                    frames = block[:usable].reshape(
                        -1, frame_size, channels
                    )

                    frame_rms = np.sqrt(
                        np.mean(frames ** 2, axis=(1, 2))
                    )

                    threshold = 10 ** (SILENCE_THRESHOLD_DB / 20)

                    silence_flags.extend(
                        (frame_rms < threshold).tolist()
                    )

                # Collect only the first 30 seconds for plots
                if collect_plot:

                    remaining = plot_limit - sum(
                        len(chunk) for chunk in plot_chunks
                    )

                    if remaining > 0:
                        mono = np.mean(block[:remaining], axis=1)
                        plot_chunks.append(mono)

            rms = np.sqrt(total_squared / max(total_samples, 1))

            rms_dbfs = 20 * np.log10(rms + 1e-12)
            peak_dbfs = 20 * np.log10(peak_amplitude + 1e-12)

            intervals = build_silence_intervals(
                silence_flags,
                duration,
            )

            silence_duration = min(
                sum(silence_flags) * FRAME_DURATION_MS / 1000, duration,
            )

            result = {
                "filename": file_path.name,
                "duration_seconds": round(duration, 3),
                "sample_rate": sample_rate,
                "channels": channels,
                "rms_dbfs": round(float(rms_dbfs), 2),
                "peak_dbfs": round(float(peak_dbfs), 2),
                "near_full_scale_ratio_percent": round(
                near_full_scale_samples / max(total_samples, 1) * 100, 6,
                ),
                "low_energy_duration_seconds": round(silence_duration, 3),

                "low_energy_ratio_percent": round(silence_duration / max(duration, 1e-12) * 100, 2,
                ),
            }

    plot_audio = (
        np.concatenate(plot_chunks)
        if plot_chunks else None
    )

    return result, intervals, plot_audio


def save_plots(filename, samples, sample_rate):

    if samples is None or len(samples) < 2:
        return

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    name = Path(filename).stem

    # Waveform
    stride = max(1, len(samples) // 100_000)

    plotted_samples = samples[::stride]
    times = np.arange(len(plotted_samples)) * stride / sample_rate

    plt.figure(figsize=(14, 4))
    plt.plot(times, plotted_samples, linewidth=0.5)
    plt.title(f"Waveform - {filename}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"waveform_{name}.png", dpi=150)
    plt.close()

    # Spectrogram
    nperseg = min(1024, len(samples))
    noverlap = int(nperseg * 0.75)

    frequencies, times, power = spectrogram(
        samples,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
    )

    power_db = 10 * np.log10(power + 1e-12)

    plt.figure(figsize=(14, 5))
    plt.pcolormesh(
        times,
        frequencies,
        power_db,
        shading="auto",
    )
    plt.title(f"Spectrogram - {filename}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.ylim(0, min(sample_rate / 2, 8000))
    plt.colorbar(label="Power (dB)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"spectrogram_{name}.png", dpi=150)
    plt.close()


def main():

    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "FFmpeg was not found. Check your PATH."
        )

    with MANIFEST_PATH.open(encoding="utf-8") as file:
        manifest = json.load(file)

    representatives = get_representative_files(manifest)

    results = []
    all_silence_intervals = {}

    for index, item in enumerate(manifest, start=1):

        filename = item["filename"]
        file_path = AUDIO_DIR / filename

        print(f"[{index}/{len(manifest)}] Analyzing {filename}")

        try:

            result, intervals, plot_audio = analyze_audio(
                file_path,
                collect_plot=filename in representatives,
            )

            results.append(result)
            all_silence_intervals[filename] = intervals

            if plot_audio is not None:
                save_plots(
                    filename,
                    plot_audio,
                    result["sample_rate"],
                )

        except Exception as error:

            print(f"ERROR: {filename}: {error}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save quality metrics
    csv_path = REPORT_DIR / "signal_quality.csv"

    if results:
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys(),
            )

            writer.writeheader()
            writer.writerows(results)

    # Save silence intervals
    silence_path = REPORT_DIR / "silence_intervals.json"

    with silence_path.open("w", encoding="utf-8") as file:
        json.dump(
            all_silence_intervals,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n========== SIGNAL ANALYSIS ==========")
    print(f"Files analyzed: {len(results)}")
    print(f"Files failed: {len(manifest) - len(results)}")
    print(f"Representative files: {sorted(representatives)}")
    print(f"Quality report: {csv_path}")
    print(f"Silence report: {silence_path}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
