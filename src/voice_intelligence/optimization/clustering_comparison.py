
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[3]

OUTPUT = ROOT / "reports/optimization"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

matrix = pd.read_csv(
    ROOT / "reports/speaker_matching/similarity_matrix.csv",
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

distance = np.clip(
    1 - similarity, 0, 2
)

np.fill_diagonal(distance, 0)


def cluster_speakers(
    threshold,
    linkage,
    cannot_link=True
):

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

                if cannot_link:

                    files_a = {
                        files[k] for k in a
                    }

                    files_b = {
                        files[k] for k in b
                    }

                    if files_a & files_b:
                        continue

                scores = similarity[
                    np.ix_(a, b)
                ]

                if linkage == "complete":
                    score = scores.min()

                elif linkage == "average":
                    score = scores.mean()

                elif linkage == "single":
                    score = scores.max()

                else:
                    raise ValueError(linkage)

                if (
                    score >= threshold
                    and score > best_score
                ):
                    best_score = score
                    best_pair = (i, j)

        if best_pair is None:
            break

        i, j = best_pair

        clusters[i] = sorted(
            clusters[i] + clusters[j]
        )

        clusters.pop(j)

    return clusters


thresholds = [
    0.80, 0.84, 0.88, 0.90, 0.92
]

results = []
memberships = []

for linkage in [
    "complete", "average", "single"
]:

    for threshold in thresholds:

        for cannot_link in [True, False]:

            clusters = cluster_speakers(
                threshold,
                linkage,
                cannot_link
            )

            labels = np.zeros(
                len(ids), dtype=int
            )

            internal_scores = []

            below_threshold_pairs = 0

            same_file_violations = 0

            multi_file_members = 0

            for cluster_id, cluster in enumerate(
                clusters
            ):

                cluster_files = [
                    files[i] for i in cluster
                ]

                same_file_violations += (
                    len(cluster_files)
                    - len(set(cluster_files))
                )

                if len(set(cluster_files)) > 1:
                    multi_file_members += len(cluster)

                for i in cluster:

                    labels[i] = cluster_id

                    memberships.append({
                        "linkage": linkage,
                        "threshold": threshold,
                        "cannot_link": cannot_link,
                        "cluster_id": cluster_id,
                        "local_speaker_id": ids[i],
                        "cluster_size": len(cluster)
                    })

                if len(cluster) > 1:

                    sub = similarity[
                        np.ix_(cluster, cluster)
                    ]

                    scores = sub[
                        np.triu_indices(
                            len(cluster), k=1
                        )
                    ]

                    internal_scores.extend(
                        scores.tolist()
                    )

                    below_threshold_pairs += int(
                        (scores < threshold).sum()
                    )

            silhouette = None

            if 1 < len(clusters) < len(ids):

                silhouette = silhouette_score(
                    distance,
                    labels,
                    metric="precomputed"
                )

            results.append({
                "linkage": linkage,
                "threshold": threshold,
                "cannot_link": cannot_link,
                "global_speakers": len(clusters),
                "singletons": sum(
                    len(c) == 1
                    for c in clusters
                ),
                "largest_cluster": max(
                    map(len, clusters)
                ),
                "multi_file_members":
                    multi_file_members,
                "same_file_violations":
                    same_file_violations,
                "below_threshold_pairs":
                    below_threshold_pairs,
                "min_internal_similarity":
                    min(internal_scores)
                    if internal_scores else None,
                "mean_internal_similarity":
                    np.mean(internal_scores)
                    if internal_scores else None,
                "silhouette_score": silhouette
            })

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT / "clustering_comparison.csv",
    index=False
)

pd.DataFrame(memberships).to_csv(
    OUTPUT / "clustering_memberships.csv",
    index=False
)

print("\nCLUSTERING COMPARISON\n")

print(
    df.round(4).to_string(index=False)
)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 5)
)

constrained = df[df["cannot_link"]]

for linkage, group in constrained.groupby(
    "linkage"
):

    group = group.sort_values("threshold")

    axes[0].plot(
        group["threshold"],
        group["global_speakers"],
        marker="o",
        label=linkage
    )

    axes[1].plot(
        group["threshold"],
        group["silhouette_score"],
        marker="o",
        label=linkage
    )

axes[0].set_ylabel("Global speakers")
axes[1].set_ylabel("Silhouette score")

for ax in axes:

    ax.set_xlabel("Similarity threshold")
    ax.legend()
    ax.grid(alpha=0.25)

axes[0].set_title("Clustering sensitivity")
axes[1].set_title("Internal cluster quality")

fig.tight_layout()

fig.savefig(
    FIGURES / "clustering_comparison.png",
    dpi=200
)

plt.close(fig)

print("\nClustering comparison completed.")
