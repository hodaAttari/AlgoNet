
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data/nlp"

st.set_page_config(
    page_title="Topic Explorer",
    layout="wide"
)

st.title("Topic Explorer")

st.caption(
    "Explore automatically discovered conversation topics."
)

st.warning(
    "Topics are experimental and depend on ASR quality."
)

required = [
    DATA / "conversation_chunks_with_topics.csv",
    DATA / "topics.csv",
    DATA / "chunk_keywords.csv"
]

if not all(p.exists() for p in required):
    st.error("Run topic_pipeline.py first.")
    st.stop()

chunks = pd.read_csv(required[0])
topics = pd.read_csv(required[1])
keywords = pd.read_csv(required[2])

modeled = chunks[chunks["topic_id"] >= 0]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Chunks", len(chunks))
c2.metric("Modeled Chunks", len(modeled))
c3.metric("Topics", len(topics))
c4.metric("Files", chunks["source_file"].nunique())

st.divider()

distribution = (
    modeled.groupby("topic_id")
    .size()
    .reset_index(name="chunk_count")
)

fig = px.bar(
    distribution,
    x="topic_id",
    y="chunk_count",
    title="Topic Distribution",
    color="topic_id"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Discovered Topics")

st.dataframe(
    topics,
    hide_index=True,
    use_container_width=True
)

topic_id = st.selectbox(
    "Select topic",
    topics["topic_id"].tolist()
)

selected = modeled[
    modeled["topic_id"] == topic_id
].copy()

files = ["All files"] + sorted(
    selected["source_file"].unique().tolist()
)

source_file = st.selectbox("Recording", files)

if source_file != "All files":
    selected = selected[
        selected["source_file"] == source_file
    ]

selected = selected.sort_values(
    "topic_strength",
    ascending=False
)

st.subheader("Related Conversation Chunks")

st.metric("Matching Chunks", len(selected))

for row in selected.itertuples(index=False):

    with st.expander(
        f"{row.chunk_id} | {row.source_file} | "
        f"{row.start_seconds:.1f}-{row.end_seconds:.1f}s"
    ):

        st.write(
            f"Topic strength: {row.topic_strength:.2%}"
        )

        st.caption(
            f"Mean ASR probability: {row.mean_probability:.3f}"
        )

        st.markdown(
            "Related speakers: "
            + str(row.local_speakers)
        )

        st.text(row.text)

        related = keywords[
            keywords["chunk_id"] == row.chunk_id
        ]

        st.dataframe(
            related[["keyword", "tfidf_score"]],
            hide_index=True
        )
