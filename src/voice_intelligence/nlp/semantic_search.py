
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "data/nlp"


class SemanticSearch:

    def __init__(self):

        metadata = json.loads(
            (DATA / "semantic_embedding_metadata.json")
            .read_text(encoding="utf-8")
        )

        self.model = SentenceTransformer(
            metadata["model"],
            device="cpu"
        )

        self.embeddings = np.load(
            DATA / "semantic_embeddings.npy",
            allow_pickle=False
        )

        index = pd.read_csv(
            DATA / "semantic_embedding_index.csv"
        )

        chunks = pd.read_csv(
            DATA / "conversation_chunks_with_topics.csv"
        )

        self.chunks = index[["chunk_id"]].merge(
            chunks,
            on="chunk_id",
            how="left",
            validate="one_to_one"
        )

        assert len(self.embeddings) == len(self.chunks)
        assert self.chunks["source_file"].notna().all()

    def search(
        self,
        query,
        top_k=5,
        source_file=None
    ):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        vector = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        scores = self.embeddings @ vector

        candidates = np.arange(
            len(self.chunks)
        )

        if source_file:

            candidates = candidates[
                self.chunks["source_file"]
                .eq(source_file).to_numpy()
            ]

        ranked = candidates[
            np.argsort(
                scores[candidates]
            )[::-1][:top_k]
        ]

        results = self.chunks.iloc[ranked].copy()

        results["similarity"] = scores[ranked]

        return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--file", default=None)

    args = parser.parse_args()

    engine = SemanticSearch()

    results = engine.search(
        args.query,
        top_k=args.top_k,
        source_file=args.file
    )

    for i, row in enumerate(
        results.itertuples(index=False),
        1
    ):

        print("\n" + "=" * 50)
        print("Rank:", i)
        print("Chunk:", row.chunk_id)
        print("File:", row.source_file)

        print(
            "Time:",
            row.start_seconds,
            "-",
            row.end_seconds
        )

        print(
            "Similarity:",
            round(row.similarity, 4)
        )

        print(
            "ASR probability:",
            row.mean_probability
        )

        print("Speakers:", row.local_speakers)
        print("Topic:", row.topic_keywords)

        if row.coverage_warning:
            print("Warning: Low ASR coverage recording")

        print("\nTEXT:")
        print(row.text)


if __name__ == "__main__":
    main()
