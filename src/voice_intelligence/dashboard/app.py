import sys
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.dashboard.config import DB_PATH
from voice_intelligence.dashboard.services.overview_service import (
    get_overview_data
)

st.set_page_config(
    page_title="AlgoNet | Overview",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ AlgoNet Voice Intelligence")
st.caption("Voice Analytics and Speaker Intelligence Platform")

st.sidebar.title("AlgoNet")
st.sidebar.caption("Voice Intelligence Dashboard")
st.sidebar.info("Database: Read-only")

if not DB_PATH.exists():
    st.error(f"Database not found: {DB_PATH}")
    st.stop()

try:
    data = get_overview_data()
except Exception as exc:
    st.error(f"Failed to load dashboard data: {exc}")
    st.stop()

audio = data["audio"]
alignment = data["alignment"]

duration_hours = (
    (audio["total_duration_seconds"] or 0) / 3600
)

global_count = len(data["global_speakers"])
local_count = len(data["local_speakers"])

# Dataset metrics

st.subheader("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Audio Files", audio["total_files"])
c2.metric("Audio Duration", f"{duration_hours:.2f} hrs")
c3.metric("Transcript Words", f"{alignment['total_words']:,}")
c4.metric("Global Speakers", global_count, f"{local_count} local")

st.divider()

# Speaker attribution

st.subheader("Transcription & Speaker Attribution")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Assignment Rate",
    f"{alignment['assignment_rate']:.2f}%"
)

c2.metric(
    "Attributed Words",
    f"{alignment['attributed_words']:,}"
)

c3.metric(
    "Unassigned Words",
    f"{alignment['unassigned_words']:,}"
)

st.progress(
    min(1.0, max(0.0, alignment["assignment_rate"] / 100))
)

st.divider()

# Language and speaker charts

left, right = st.columns(2)

with left:
    st.subheader("Language Distribution")

    languages = pd.DataFrame(audio["languages"])

    if not languages.empty:
        st.bar_chart(
            languages.set_index("language")["file_count"]
        )
    else:
        st.info("No language data available.")

with right:
    st.subheader("Top 10 Global Speakers")

    top = pd.DataFrame(data["top_speakers"])

    if not top.empty:
        top = top[
            ["global_speaker_id", "total_words"]
        ].sort_values("total_words", ascending=True)

        st.bar_chart(
            top.set_index("global_speaker_id"),
            horizontal=True
        )
    else:
        st.info("No speaker data available.")

st.divider()

# Alignment and pipeline

left, right = st.columns(2)

with left:
    st.subheader("Alignment Status")

    statuses = pd.DataFrame(alignment["statuses"])

    if not statuses.empty:
        st.bar_chart(
            statuses.set_index("alignment_status")["word_count"]
        )
    else:
        st.info("No alignment data available.")

with right:
    st.subheader("Processing Pipeline")

    runs = pd.DataFrame(data["processing_runs"])

    if not runs.empty:
        columns = [
            "stage",
            "model",
            "method",
            "total_files",
            "successful",
            "failed",
        ]

        st.dataframe(
            runs[columns].fillna("—"),
            use_container_width=True,
            hide_index=True
        )

st.divider()

# Dataset health

st.subheader("Dataset Health")

h1, h2, h3 = st.columns(3)

h1.metric("Local Speakers", local_count)
h2.metric("Unmapped Speakers", data["unmapped_count"])
h3.metric("Processing Stages", len(data["processing_runs"]))

st.caption("AlgoNet Voice Intelligence | Phase 8")
