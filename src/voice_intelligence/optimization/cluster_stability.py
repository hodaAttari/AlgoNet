
from pathlib import Path
from itertools import combinations

import sqlite3

import pandas as pd

from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[3]

OUTPUT = ROOT / "reports/optimization"

members = pd.read_csv(
    OUTPUT / "clustering_memberships.csv"
)


def cluster_pairs(labels):

    groups = {}

    for speaker, label in labels.items():

        groups.setdefault(
            label, []
        ).append(speaker)

    return {
        tuple(sorted(pair))
        for group in groups.values()
        for pair in combinations(group, 2)
    }


# Baseline before human review
baseline = members[
    (members["linkage"] == "complete")
    & (members["threshold"] == 0.90)
    & (members["cannot_link"] == True)
].set_index(
    "local_speaker_id"
)["cluster_id"]

assert baseline.index.is_unique

baseline = baseline.sort_index()

baseline_pairs = cluster_pairs(baseline)

results = []

for config, group in members.groupby(
    ["linkage", "threshold", "cannot_link"]
):

    linkage, threshold, cannot_link = config

    candidate = group.set_index(
        "local_speaker_id"
    )["cluster_id"]

    assert candidate.index.is_unique

    assert set(candidate.index) == set(
        baseline.index
    )

    candidate = candidate.reindex(
        baseline.index
    )

    pairs = cluster_pairs(candidate)

    union = baseline_pairs | pairs
    intersection = baseline_pairs & pairs

    results.append({
        "linkage": linkage,
        "threshold": threshold,
        "cannot_link": cannot_link,
        "ARI_vs_baseline": adjusted_rand_score(
            baseline, candidate
        ),
        "pairwise_jaccard": (
            len(intersection) / len(union)
            if union else 1.0
        ),
        "retained_pairs": len(intersection),
        "new_pairs": len(
            pairs - baseline_pairs
        ),
        "removed_pairs": len(
            baseline_pairs - pairs
        )
    })

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT / "cluster_stability.csv",
    index=False
)

print("\nSTABILITY COMPARISON\n")
print(df.round(4).to_string(index=False))


# Compare against the reviewed database baseline
DB_PATH = ROOT / "data/database/algonet_phase6.db"

with sqlite3.connect(
    f"{DB_PATH.as_uri()}?mode=ro",
    uri=True
) as conn:

    reviewed = pd.read_sql_query(
        """
        SELECT
            local_speaker_id,
            global_speaker_id
        FROM speaker_memberships
        """,
        conn
    )

reviewed = reviewed.set_index(
    "local_speaker_id"
)["global_speaker_id"]

common = baseline.index.intersection(
    reviewed.index
)

before_review = baseline.loc[common]
after_review = reviewed.loc[common]

before_pairs = cluster_pairs(before_review)
after_pairs = cluster_pairs(after_review)

print("\nREVIEWED DATABASE COMPARISON")

print("Common speakers:", len(common))

print(
    "ARI:",
    adjusted_rand_score(
        before_review,
        after_review
    )
)

changes = []

for a, b in sorted(
    before_pairs - after_pairs
):

    changes.append({
        "speaker_a": a,
        "speaker_b": b,
        "change": "removed_after_review"
    })

for a, b in sorted(
    after_pairs - before_pairs
):

    changes.append({
        "speaker_a": a,
        "speaker_b": b,
        "change": "added_after_review"
    })

changes = pd.DataFrame(
    changes,
    columns=[
        "speaker_a",
        "speaker_b",
        "change"
    ]
)

changes.to_csv(
    OUTPUT / "reviewed_baseline_changes.csv",
    index=False
)

print(changes.to_string(index=False))

print("\nStability reports saved.")
