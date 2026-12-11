
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]

REPORT_DIR = ROOT / "reports/evaluation"
FIGURE_DIR = REPORT_DIR / "figures_v2"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    REPORT_DIR / "error_timeline.csv"
)

for clip_id, group in df.groupby("clip_id"):

    fig, ax = plt.subplots(
        figsize=(16, 5)
    )

    layers = [
        (
            group["reference_speakers"] > 0,
            30,
            "green"
        ),
        (
            group["predicted_speakers"] > 0,
            20,
            "blue"
        ),
        (
            group["asr_active"],
            10,
            "purple"
        ),
        (
            group["both_missing"],
            0,
            "red"
        )
    ]

    for condition, y, color in layers:

        intervals = [
            (
                row.relative_start,
                row.duration_seconds
            )
            for row in group[
                condition
            ].itertuples(index=False)
        ]

        ax.broken_barh(
            intervals,
            (y, 7),
            facecolors=color
        )

    ax.set_yticks([3.5, 13.5, 23.5, 33.5])

    ax.set_yticklabels([
        "Both missing",
        "ASR",
        "Diarization",
        "Gold reference"
    ])

    ax.set_xlabel("Clip-relative time (seconds)")

    ax.set_title(
        f"Error Timeline - {clip_id}"
    )

    ax.set_xlim(
        0,
        group["relative_end"].max()
    )

    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    output = FIGURE_DIR / f"{clip_id}_errors.png"

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output)
