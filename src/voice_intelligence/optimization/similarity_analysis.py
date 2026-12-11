
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

INPUT = (
    ROOT
    / "reports/speaker_matching/similarity_matrix.csv"
)

OUTPUT = ROOT / "reports/optimization"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

matrix = pd.read_csv(INPUT, index_col=0)

matrix.index = matrix.index.astype(str)
matrix.columns = matrix.columns.astype(str)

if set(matrix.index) != set(matrix.columns):
    raise ValueError("Similarity matrix labels mismatch")

matrix = matrix.loc[matrix.index, matrix.index]

values = matrix.to_numpy(dtype=float)

assert np.isfinite(values).all()
assert np.allclose(values, values.T, atol=1e-5)
assert np.allclose(np.diag(values), 1, atol=1e-5)
assert np.all((values >= -1.00001) & (values <= 1.00001))

pairs = []

for i in range(len(matrix)):
    for j in range(i + 1, len(matrix)):

        speaker_a = matrix.index[i]
        speaker_b = matrix.index[j]

        file_a = speaker_a.split("_SPEAKER_")[0]
        file_b = speaker_b.split("_SPEAKER_")[0]

        pairs.append({
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "file_a": file_a,
            "file_b": file_b,
            "similarity": float(values[i, j]),
            "same_file": file_a == file_b
        })

df = pd.DataFrame(pairs)

df.to_csv(
    OUTPUT / "all_similarity_pairs.csv",
    index=False,
    encoding="utf-8-sig"
)

cross = df[~df["same_file"]]
within = df[df["same_file"]]

print("\nMATRIX SHAPE:", matrix.shape)
print("TOTAL PAIRS:", len(df))
print("CROSS-FILE PAIRS:", len(cross))
print("SAME-FILE PAIRS:", len(within))

print("\nCROSS-FILE STATISTICS")

print(
    cross["similarity"].describe(
        percentiles=[
            0.25, 0.5, 0.75,
            0.90, 0.95, 0.99
        ]
    )
)

print("\nTOP 20 CROSS-FILE PAIRS")

print(
    cross.nlargest(20, "similarity")
    .to_string(index=False)
)

thresholds = np.arange(
    0.60, 0.981, 0.02
)

summary = []

for threshold in thresholds:

    count = int(
        (cross["similarity"] >= threshold).sum()
    )

    same_file_count = int(
        (within["similarity"] >= threshold).sum()
    )

    summary.append({
        "threshold": round(float(threshold), 2),
        "cross_file_candidates": count,
        "same_file_candidates": same_file_count,
        "cross_file_candidate_rate":
            count / len(cross)
            if len(cross) else 0
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUTPUT / "threshold_candidate_statistics.csv",
    index=False
)

print("\nTHRESHOLD STATISTICS")
print(summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))

bins = np.linspace(-1, 1, 81)

ax.hist(
    cross["similarity"],
    bins=bins,
    alpha=0.65,
    label="Cross-file pairs",
    density=True
)

if not within.empty:
    ax.hist(
        within["similarity"],
        bins=bins,
        alpha=0.45,
        label="Same-file pairs",
        density=True
    )

ax.axvline(
    0.9,
    linestyle="--",
    label="Baseline threshold"
)

ax.set_xlabel("Cosine similarity")
ax.set_ylabel("Density")
ax.set_title("Speaker Similarity Distribution")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "similarity_distribution.png",
    dpi=200
)

plt.close(fig)

print("\nReports saved.")
