
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF


ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "data/nlp"
REPORT = ROOT / "reports/nlp"

DATA.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)


TARGET_WORDS = 100
MAX_DURATION = 90.0
MAX_GAP = 10.0
N_TOPICS = 8


STOPWORDS = """
از به در با برای که و یا را رو این آن اون یک
من تو ما شما او آنها اونا هم همین خیلی فقط
اگر اما ولی چون پس تا نه بله آره هست است
بود شد شده میشه می شود یه دیگه یعنی مثلا
خب حالا چه چی چرا چطور کجا وقتی هر همه
خود خودم خودش اینجا اونجا باید شاید
""".split()


# ==============================
# Phase 12.7: Chunking
# ==============================

segments = pd.read_csv(
    DATA / "normalized_segments.csv",
    keep_default_na=False
)

words = pd.read_csv(
    DATA / "normalized_words.csv",
    keep_default_na=False
)

words["probability"] = pd.to_numeric(
    words["probability"],
    errors="coerce"
)

segments = segments.sort_values(
    [
        "audio_file_id",
        "start_seconds",
        "segment_index"
    ]
)

word_groups = {
    key: group
    for key, group in words.groupby("segment_id")
}

chunks = []


def make_chunk(rows):

    frame = pd.DataFrame(rows)

    segment_ids = [
        int(x) for x in frame["segment_id"]
    ]

    related = [
        word_groups[sid]
        for sid in segment_ids
        if sid in word_groups
    ]

    chunk_words = (
        pd.concat(related, ignore_index=True)
        if related else words.iloc[:0]
    )

    assigned = chunk_words[
        chunk_words["local_speaker_id"] != ""
    ]

    start = float(frame["start_seconds"].min())
    end = float(frame["end_seconds"].max())

    mean_probability = (
        chunk_words["probability"].mean()
    )

    return {
        "chunk_id": f"CHUNK_{len(chunks)+1:05d}",
        "source_file": frame.iloc[0]["source_file"],
        "audio_file_id": int(
            frame.iloc[0]["audio_file_id"]
        ),
        "language": frame.iloc[0]["language"],
        "language_probability": float(
            frame.iloc[0]["language_probability"]
        ),
        "start_seconds": start,
        "end_seconds": end,
        "duration_seconds": round(end - start, 3),

        "raw_text": " ".join(
            frame["raw_text"].astype(str)
        ),

        "text": " ".join(
            frame["normalized_text"].astype(str)
        ),

        "search_text": " ".join(
            frame["search_text"].astype(str)
        ),

        "word_count": int(
            frame["normalized_word_count"].sum()
        ),

        "asr_word_count": len(chunk_words),

        "segment_count": len(frame),

        "segment_ids": json.dumps(segment_ids),

        "local_speakers": json.dumps(
            sorted(
                assigned["local_speaker_id"].unique()
            ),
            ensure_ascii=False
        ),

        "global_speakers": json.dumps(
            sorted(
                x for x in
                assigned["global_speaker_id"].unique()
                if x
            ),
            ensure_ascii=False
        ),

        "mean_probability": (
            float(mean_probability)
            if pd.notna(mean_probability)
            else None
        ),

        "assignment_rate": (
            len(assigned) / len(chunk_words)
            if len(chunk_words) else None
        ),

        "coverage_warning": (
            frame.iloc[0]["source_file"] == "16.m4a"
        )
    }


for audio_id, group in segments.groupby(
    "audio_file_id"
):

    current = []
    current_words = 0
    current_start = None
    current_end = None

    for row in group.to_dict("records"):

        start = float(row["start_seconds"])
        end = float(row["end_seconds"])

        count = int(row["normalized_word_count"])

        if current:

            gap = start - current_end

            projected_duration = (
                max(current_end, end)
                - current_start
            )

            should_split = (
                current_words >= TARGET_WORDS
                or projected_duration > MAX_DURATION
                or gap > MAX_GAP
            )

            if should_split:

                chunks.append(
                    make_chunk(current)
                )

                current = []
                current_words = 0
                current_start = None
                current_end = None

        current.append(row)

        current_words += count

        current_start = (
            start if current_start is None
            else min(current_start, start)
        )

        current_end = (
            end if current_end is None
            else max(current_end, end)
        )

    if current:
        chunks.append(make_chunk(current))


chunks = pd.DataFrame(chunks)

# Verify that every original segment is retained once.

exported_ids = [
    segment_id
    for value in chunks["segment_ids"]
    for segment_id in json.loads(value)
]

assert len(exported_ids) == len(segments)

assert sorted(exported_ids) == sorted(
    segments["segment_id"].astype(int)
)

assert chunks["asr_word_count"].sum() == len(words)

chunks.to_csv(
    DATA / "conversation_chunks.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== CHUNKING ==========")
print("Files:", chunks["source_file"].nunique())
print("Chunks:", len(chunks))
print("Segments retained:", len(exported_ids))
print("ASR words retained:", chunks["asr_word_count"].sum())
print("Mean words per chunk:", chunks["word_count"].mean())
print("Mean chunk duration:", chunks["duration_seconds"].mean())


# ==============================
# Phase 12.8: Keywords
# ==============================

# Persian topic analysis only.
# Keep other languages in conversation_chunks.csv.

eligible = chunks[
    (chunks["language"] == "fa")
    & (chunks["word_count"] >= 10)
    & chunks["search_text"].str.strip().ne("")
].copy().reset_index(drop=True)

if len(eligible) < 2:
    raise ValueError("Insufficient Persian chunks")

vectorizer = TfidfVectorizer(
    stop_words=STOPWORDS,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.90,
    max_features=5000,
    sublinear_tf=True
)

X = vectorizer.fit_transform(
    eligible["search_text"]
)

features = vectorizer.get_feature_names_out()

keyword_rows = []

for i, row in eligible.iterrows():

    sparse_row = X[i]

    ranked = sorted(
        zip(sparse_row.indices, sparse_row.data),
        key=lambda item: item[1],
        reverse=True
    )[:10]

    for rank, (feature_id, score) in enumerate(
        ranked, 1
    ):

        keyword_rows.append({
            "chunk_id": row["chunk_id"],
            "source_file": row["source_file"],
            "rank": rank,
            "keyword": features[feature_id],
            "tfidf_score": float(score)
        })

pd.DataFrame(keyword_rows).to_csv(
    DATA / "chunk_keywords.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== KEYWORDS ==========")
print("Eligible Persian chunks:", len(eligible))
print("Vocabulary:", len(features))
print("Keyword records:", len(keyword_rows))


# ==============================
# Phase 12.9: Topic Modeling
# ==============================

# Remove chunks without usable TF-IDF features.

valid = np.asarray(X.getnnz(axis=1)).ravel() > 0

eligible = eligible.loc[valid].reset_index(drop=True)
X = X[valid]

topic_count = min(
    N_TOPICS,
    X.shape[0],
    X.shape[1]
)

if topic_count < 2:
    raise ValueError("Insufficient topic features")

model = NMF(
    n_components=topic_count,
    init="nndsvda",
    random_state=42,
    max_iter=500
)

W = model.fit_transform(X)
H = model.components_

topic_rows = []

for topic_id, component in enumerate(H):

    top_indices = component.argsort()[::-1][:12]

    keywords = [
        features[i]
        for i in top_indices
    ]

    topic_rows.append({
        "topic_id": topic_id,
        "topic_keywords": " | ".join(keywords)
    })

    print(
        f"\nTopic {topic_id}:",
        " | ".join(keywords)
    )

topics = pd.DataFrame(topic_rows)

topics.to_csv(
    DATA / "topics.csv",
    index=False,
    encoding="utf-8-sig"
)

# Normalize topic weights for interpretation.
# These values are not calibrated probabilities.

row_sums = W.sum(axis=1, keepdims=True)

weights = np.divide(
    W,
    row_sums,
    out=np.zeros_like(W),
    where=row_sums > 0
)

eligible["topic_id"] = weights.argmax(axis=1)

eligible["topic_strength"] = weights.max(axis=1)

eligible.loc[
    row_sums.ravel() == 0,
    "topic_id"
] = -1

eligible["topic_weights"] = [
    json.dumps(row.tolist())
    for row in weights
]

assignments = eligible[
    [
        "chunk_id",
        "topic_id",
        "topic_strength",
        "topic_weights"
    ]
]

chunks = chunks.merge(
    assignments,
    on="chunk_id",
    how="left",
    validate="one_to_one"
)

chunks["topic_id"] = (
    chunks["topic_id"].fillna(-1).astype(int)
)

chunks = chunks.merge(
    topics,
    on="topic_id",
    how="left"
)

chunks.to_csv(
    DATA / "conversation_chunks_with_topics.csv",
    index=False,
    encoding="utf-8-sig"
)

topic_summary = (
    chunks[chunks["topic_id"] >= 0]
    .groupby("topic_id")
    .agg(
        chunk_count=("chunk_id", "count"),
        file_count=("source_file", "nunique"),
        total_words=("word_count", "sum"),
        mean_topic_strength=("topic_strength", "mean")
    )
    .reset_index()
)

topic_summary.to_csv(
    REPORT / "topic_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "total_chunks": len(chunks),
    "modeled_chunks": int(
        (chunks["topic_id"] >= 0).sum()
    ),
    "unmodeled_chunks": int(
        (chunks["topic_id"] < 0).sum()
    ),
    "topic_count": topic_count,
    "vocabulary_size": len(features),
    "nmf_reconstruction_error": float(
        model.reconstruction_err_
    ),
    "nmf_iterations": int(model.n_iter_),
    "target_words": TARGET_WORDS,
    "max_duration": MAX_DURATION,
    "max_gap": MAX_GAP
}

(REPORT / "topic_pipeline_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n========== TOPIC SUMMARY ==========")
print(topic_summary.round(4).to_string(index=False))

print("\n========== PIPELINE SUMMARY ==========")
print(json.dumps(summary, indent=2))

print("\nTopic pipeline completed.")
