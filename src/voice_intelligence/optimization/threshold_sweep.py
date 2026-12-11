
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

OUTPUT = ROOT / "reports/optimization"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

matrix = pd.read_csv(
    ROOT
    / "reports/speaker_matching/similarity_matrix.csv",
    index_col=0
)

matrix.index = matrix.index.astype(str)
matrix.columns = matrix.columns.astype(str)

matrix = matrix.loc[matrix.index, matrix.index]

ids = list(matrix.index)

similarity = matrix.to_numpy(dtype=float)

files = [
    speaker.split("_SPEAKER_")[0]
    for speaker in ids
]


def cluster_speakers(threshold):

    clusters = [
        [i] for i in range(len(ids))
    ]

    while True:

        best_pair = None
        best_score = -np.inf

        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):

                a = clusters[i]
                b = clusters[j]

                files_a = {files[k] for k in a}
                files_b = {files[k] for k in b}

                # Experimental cannot-link rule
                if files_a & files_b:
                    continue

                score = float(
                    similarity[np.ix_(a, b)].min()
                )

                if (
                    score >= threshold
                    and score > best_score
                ):
                    best_pair = (i, j)
                    best_score = score

        if best_pair is None:
            break

        i, j = best_pair

        clusters[i] = sorted(
            clusters[i] + clusters[j]
        )

        clusters.pop(j)

    return clusters


results = []
memberships = []

thresholds = [
    round(float(t), 2)
    for t in np.arange(0.60, 0.981, 0.02)
]

for threshold in thresholds:

    clusters = cluster_speakers(threshold)

    singleton_count = sum(
        len(c) == 1 for c in clusters
    )

    multi_file_clusters = [
        c for c in clusters
        if len({files[i] for i in c}) > 1
    ]

    multi_file_members = sum(
        len(c) for c in multi_file_clusters
    )

    internal_scores = []

    for cluster_id, cluster in enumerate(clusters):

        for index in cluster:

            memberships.append({
                "threshold": threshold,
                "cluster_id": cluster_id,
                "local_speaker_id": ids[index],
                "cluster_size": len(cluster)
            })

        if len(cluster) > 1:

            sub = similarity[
                np.ix_(cluster, cluster)
            ]

            upper = sub[
                np.triu_indices(
                    len(cluster), k=1
                )
            ]

            internal_scores.extend(upper.tolist())

    result = {
        "threshold": threshold,
        "global_speakers": len(clusters),
        "singleton_count": singleton_count,
        "multi_file_clusters":
            len(multi_file_clusters),
        "largest_cluster":
            max(map(len, clusters)),
        "multi_file_members":
            multi_file_members,
        "cross_file_membership_rate":
            multi_file_members / len(ids),
        "minimum_internal_similarity":
            min(internal_scores)
            if internal_scores else None,
        "mean_internal_similarity":
            np.mean(internal_scores)
            if internal_scores else None
    }

    results.append(result)

    print(result)

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT / "threshold_sweep.csv",
    index=False
)

pd.DataFrame(memberships).to_csv(
    OUTPUT / "threshold_memberships.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    df["threshold"],
    df["global_speakers"],
    marker="o",
    label="Global speakers"
)

ax.plot(
    df["threshold"],
    df["singleton_count"],
    marker="s",
    label="Singleton clusters"
)

ax.axvline(
    0.9,
    linestyle="--",
    label="Baseline threshold"
)

ax.set_xlabel("Similarity threshold")
ax.set_ylabel("Number of clusters")
ax.set_title("Speaker Clustering Sensitivity")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES / "threshold_sweep.png",
    dpi=200
)

plt.close(fig)

print("\nThreshold sweep completed.")
