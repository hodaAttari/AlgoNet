
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.manifold import MDS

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

matrix = matrix.loc[
    matrix.index, matrix.index
]

ids = list(matrix.index)

similarity = matrix.to_numpy(
    dtype=float
)

distance = np.sqrt(
    np.clip(
        2 * (1 - similarity),
        0,
        4
    )
)

np.fill_diagonal(distance, 0)

model = MDS(
    n_components=2,
    metric="precomputed",
    random_state=42,
    n_init=8,
    max_iter=500
)

coordinates = model.fit_transform(
    distance
)

positions = pd.DataFrame({
    "local_speaker_id": ids,
    "x": coordinates[:, 0],
    "y": coordinates[:, 1]
})

memberships = pd.read_csv(
    OUTPUT / "threshold_memberships.csv"
)

baseline = memberships[
    memberships["threshold"] == 0.90
]

positions = positions.merge(
    baseline[
        [
            "local_speaker_id",
            "cluster_id",
            "cluster_size"
        ]
    ],
    on="local_speaker_id",
    how="left",
    validate="one_to_one"
)

positions.to_csv(
    OUTPUT / "speaker_coordinates.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(15, 11)
)

singletons = positions[
    positions["cluster_size"] == 1
]

ax.scatter(
    singletons["x"],
    singletons["y"],
    color="lightgray",
    s=45,
    alpha=0.7,
    label="Singleton speakers"
)

shared = positions[
    positions["cluster_size"] > 1
]

for cluster_id, group in shared.groupby(
    "cluster_id"
):

    ax.scatter(
        group["x"],
        group["y"],
        s=85,
        label=f"Cluster {cluster_id}"
    )

    for row in group.itertuples(
        index=False
    ):

        ax.annotate(
            row.local_speaker_id,
            (row.x, row.y),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points"
        )

ax.set_title(
    "Speaker Embedding Space - MDS"
)

ax.set_xlabel("MDS Dimension 1")
ax.set_ylabel("MDS Dimension 2")

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "speaker_embedding_space.png",
    dpi=220
)

plt.close(fig)

print("Speakers:", len(positions))
print("MDS stress:", model.stress_)
print("Visualization saved.")
