
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "data/nlp"

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

chunks = pd.read_csv(
    DATA / "conversation_chunks.csv"
)

chunks = chunks[
    chunks["text"].fillna("").str.strip().ne("")
].reset_index(drop=True)

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

embeddings = model.encode(
    chunks["text"].tolist(),
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

assert len(embeddings) == len(chunks)
assert np.isfinite(embeddings).all()

np.save(
    DATA / "semantic_embeddings.npy",
    embeddings
)

chunks[[
    "chunk_id",
    "source_file",
    "start_seconds",
    "end_seconds"
]].to_csv(
    DATA / "semantic_embedding_index.csv",
    index=False,
    encoding="utf-8-sig"
)

metadata = {
    "model": MODEL_NAME,
    "chunk_count": len(chunks),
    "embedding_dimension": embeddings.shape[1],
    "normalized_embeddings": True
}

(DATA / "semantic_embedding_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print(json.dumps(metadata, indent=2))
print("Semantic embeddings saved.")
