
import sys
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[4]

sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.nlp.semantic_search import SemanticSearch

AUDIO_DIR = ROOT / "Audio"
DATA = ROOT / "data/nlp"

st.set_page_config(
    page_title="Semantic Search",
    layout="wide"
)

st.title("Semantic Conversation Search")

st.caption(
    "Search conversations by meaning, not only keywords."
)


@st.cache_resource
def load_engine():
    return SemanticSearch()


@st.cache_data
def extract_audio(source_file, start, end):

    path = (AUDIO_DIR / source_file).resolve()

    if not path.is_relative_to(AUDIO_DIR.resolve()):
        raise ValueError("Invalid audio path")

    if not path.exists():
        raise FileNotFoundError(path)

    if end <= start:
        raise ValueError("Invalid audio interval")

    result = subprocess.run(
        [
            "ffmpeg",
            "-v", "error",
            "-ss", str(start),
            "-i", str(path),
            "-t", str(end - start),
            "-vn",
            "-c:a", "pcm_s16le",
            "-f", "wav",
            "pipe:1"
        ],
        capture_output=True,
        check=True
    )

    return result.stdout


index = pd.read_csv(
    DATA / "semantic_embedding_index.csv"
)

files = ["All files"] + sorted(
    index["source_file"].unique().tolist()
)

with st.form("semantic_search_form"):

    query = st.text_input(
        "Search query",
        placeholder="مثلاً مکالمات مربوط به غذا و آشپزی"
    )

    c1, c2 = st.columns(2)

    source_file = c1.selectbox(
        "Recording",
        files
    )

    top_k = c2.slider(
        "Number of results",
        min_value=1,
        max_value=20,
        value=5
    )

    submitted = st.form_submit_button(
        "Search",
        type="primary"
    )

if submitted:

    if not query.strip():

        st.warning("Enter a search query.")

    else:

        with st.spinner("Searching conversations..."):

            engine = load_engine()

            results = engine.search(
                query,
                top_k=top_k,
                source_file=(
                    None if source_file == "All files"
                    else source_file
                )
            )

        st.session_state["semantic_results"] = results
        st.session_state["semantic_query"] = query

results = st.session_state.get("semantic_results")

if results is not None:

    st.subheader(
        f"Results for: {st.session_state['semantic_query']}"
    )

    st.metric("Results", len(results))

    for rank, row in enumerate(
        results.itertuples(index=False), 1
    ):

        with st.container(border=True):

            st.markdown(
                f"### {rank}. {row.source_file}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Cosine Similarity",
                f"{row.similarity:.3f}"
            )

            c2.metric(
                "ASR Probability",
                f"{row.mean_probability:.3f}"
            )

            c3.metric(
                "Speaker Assignment",
                f"{row.assignment_rate:.1%}"
            )

            st.caption(
                f"Timestamp: {row.start_seconds:.2f}"
                f" - {row.end_seconds:.2f}s"
            )

            if row.coverage_warning:
                st.warning(
                    "Recording has low ASR coverage."
                )

            st.write(
                "Speakers:", row.local_speakers
            )

            st.write(
                "Topic:", row.topic_keywords
            )

            st.text(row.text)

            if st.button(
                "Load audio",
                key=f"audio_{row.chunk_id}"
            ):

                st.session_state[
                    "active_audio_chunk"
                ] = row.chunk_id

            if (
                st.session_state.get("active_audio_chunk")
                == row.chunk_id
            ):

                try:

                    audio = extract_audio(
                        row.source_file,
                        row.start_seconds,
                        row.end_seconds
                    )

                    st.audio(audio, format="audio/wav")

                except Exception as exc:

                    st.error(f"Audio unavailable: {exc}")

st.caption(
    "Similarity and ASR probability are not "
    "calibrated measures of answer correctness."
)
