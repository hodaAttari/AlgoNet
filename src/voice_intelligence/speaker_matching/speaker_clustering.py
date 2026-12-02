
import argparse
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = PROJECT_ROOT / "reports" / "speaker_matching"

INDEX_PATH = INPUT_DIR / "speaker_index.json"
MATRIX_PATH = INPUT_DIR / "similarity_matrix.csv"

MAPPING_PATH = INPUT_DIR / "speaker_mapping.json"
REPORT_PATH = INPUT_DIR / "speaker_matching_report.md"


def atomic_write_json(path, data):
    temp_path = path.with_suffix(path.suffix + ".tmp")

    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temp_path.replace(path)


def load_data():
    with open(INDEX_PATH, encoding="utf-8") as f:
        speaker_index = json.load(f)

    matrix = pd.read_csv(
        MATRIX_PATH,
        index_col=0,
    )

    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)

    metadata = {
        item["speaker_id"]: item
        for item in speaker_index
    }

    if len(metadata) != len(speaker_index):
        raise ValueError("Duplicate speaker IDs in index.")

    if set(matrix.index) != set(metadata):
        raise ValueError("Matrix and speaker index do not match.")

    if set(matrix.columns) != set(metadata):
        raise ValueError("Matrix columns do not match speaker index.")

    matrix = matrix.loc[matrix.index, matrix.index]

    if not np.isfinite(matrix.values).all():
        raise ValueError("Similarity matrix contains invalid values.")

    if not np.allclose(matrix.values, matrix.values.T, atol=1e-5):
        raise ValueError("Similarity matrix is not symmetric.")

    return metadata, matrix


def get_cluster_similarity(cluster_a, cluster_b, matrix):
    """
    Complete-link similarity:
    Minimum pairwise similarity between two clusters.
    """
    similarities = [
        float(matrix.loc[a, b])
        for a in cluster_a
        for b in cluster_b
    ]

    return min(similarities)


def can_merge(cluster_a, cluster_b, metadata):
    """
    Prevent merging speakers originating from the same file.
    """
    files_a = {
        metadata[speaker]["source_file"]
        for speaker in cluster_a
    }

    files_b = {
        metadata[speaker]["source_file"]
        for speaker in cluster_b
    }

    return len(files_a.intersection(files_b)) == 0


def agglomerative_clustering(metadata, matrix, threshold):

    clusters = [
        {speaker_id}
        for speaker_id in matrix.index
    ]

    print(f"Initial clusters: {len(clusters)}")
    print(f"Similarity threshold: {threshold}")

    merge_count = 0

    while True:

        best_candidate = None

        for i, j in combinations(range(len(clusters)), 2):

            cluster_a = clusters[i]
            cluster_b = clusters[j]

            if not can_merge(cluster_a, cluster_b, metadata):
                continue

            similarity = get_cluster_similarity(
                cluster_a,
                cluster_b,
                matrix,
            )

            if similarity < threshold:
                continue

            candidate = (
                similarity,
                tuple(sorted(cluster_a)),
                tuple(sorted(cluster_b)),
                i,
                j,
            )

            if (
                best_candidate is None
                or candidate[:3] > best_candidate[:3]
            ):
                best_candidate = candidate

        if best_candidate is None:
            break

        similarity, _, _, i, j = best_candidate

        merged = clusters[i] | clusters[j]

        clusters = [
            cluster
            for k, cluster in enumerate(clusters)
            if k not in (i, j)
        ]

        clusters.append(merged)

        merge_count += 1

        print(
            f"Merge {merge_count}: "
            f"{len(merged)} speakers, "
            f"similarity={similarity:.4f}"
        )

    clusters.sort(
        key=lambda cluster: tuple(sorted(cluster))
    )

    print(f"\nTotal merges: {merge_count}")
    print(f"Final clusters: {len(clusters)}")

    return clusters


def build_mapping(clusters, metadata, matrix, threshold):

    global_clusters = []

    for index, cluster in enumerate(clusters, start=1):

        members = sorted(cluster)

        files = sorted({
            metadata[speaker]["source_file"]
            for speaker in members
        })

        similarities = [
            float(matrix.loc[a, b])
            for a, b in combinations(members, 2)
        ]

        global_clusters.append({
            "global_speaker_id": (
                f"GLOBAL_SPEAKER_{index:03d}"
            ),
            "member_count": len(members),
            "source_files": files,
            "min_internal_similarity": (
                round(min(similarities), 6)
                if similarities else None
            ),
            "mean_internal_similarity": (
                round(float(np.mean(similarities)), 6)
                if similarities else None
            ),
            "members": [
                {
                    "speaker_id": speaker,
                    "source_file": metadata[speaker]["source_file"],
                    "embedding_count": metadata[speaker].get(
                        "embedding_count", 0
                    ),
                    "speech_seconds": metadata[speaker].get(
                        "speech_seconds", 0
                    ),
                }
                for speaker in members
            ],
        })

    return {
        "model": "ECAPA-TDNN",
        "method": "Constrained Complete-Link Agglomerative Clustering",
        "threshold": threshold,
        "total_local_speakers": len(metadata),
        "total_global_speakers": len(global_clusters),
        "clusters": global_clusters,
    }


def generate_report(mapping):

    clusters = mapping["clusters"]

    matched = [
        cluster for cluster in clusters
        if cluster["member_count"] > 1
    ]

    singletons = [
        cluster for cluster in clusters
        if cluster["member_count"] == 1
    ]

    lines = [
        "# Cross-file Speaker Matching Report",
        "",
        "## Configuration",
        "",
        f"- Model: {mapping['model']}",
        f"- Method: {mapping['method']}",
        f"- Threshold: {mapping['threshold']}",
        "",
        "## Summary",
        "",
        f"- Local speakers: {mapping['total_local_speakers']}",
        f"- Global speakers: {mapping['total_global_speakers']}",
        f"- Matched clusters: {len(matched)}",
        f"- Singleton clusters: {len(singletons)}",
        "",
        "## Global Speaker Assignments",
        "",
    ]

    for cluster in clusters:

        lines.extend([
            f"### {cluster['global_speaker_id']}",
            "",
            f"- Members: {cluster['member_count']}",
            f"- Source files: {', '.join(cluster['source_files'])}",
            f"- Minimum internal similarity: "
            f"{cluster['min_internal_similarity']}",
            "",
        ])

        for member in cluster["members"]:
            lines.append(
                f"- `{member['speaker_id']}` "
                f"({member['source_file']})"
            )

        lines.append("")

    lines.extend([
        "## Constraints",
        "",
        "- Speakers from the same source file "
        "cannot belong to the same cluster.",
        "- Complete-link similarity is used.",
        "- Every cross-cluster merge must satisfy "
        "the configured threshold.",
        "",
        "## Evaluation Notes",
        "",
        "These assignments are automatic predictions. "
        "Manual listening and validation are required "
        "before treating Global IDs as confirmed identities.",
        "",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
    )

    args = parser.parse_args()

    if not -1 <= args.threshold <= 1:
        raise ValueError("Threshold must be between -1 and 1.")

    print("Loading speaker data...")

    metadata, matrix = load_data()

    print(f"Local speakers: {len(metadata)}")
    print(f"Matrix shape: {matrix.shape}")

    clusters = agglomerative_clustering(
        metadata,
        matrix,
        args.threshold,
    )

    mapping = build_mapping(
        clusters,
        metadata,
        matrix,
        args.threshold,
    )

    atomic_write_json(
        MAPPING_PATH,
        mapping,
    )

    generate_report(mapping)

    print("\n========== CLUSTERING REPORT ==========")

    print(
        "Local speakers:",
        mapping["total_local_speakers"],
    )

    print(
        "Global speakers:",
        mapping["total_global_speakers"],
    )

    print(
        "Matched clusters:",
        sum(
            c["member_count"] > 1
            for c in mapping["clusters"]
        ),
    )

    print(
        "Singleton clusters:",
        sum(
            c["member_count"] == 1
            for c in mapping["clusters"]
        ),
    )

    print(f"\nMapping: {MAPPING_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
