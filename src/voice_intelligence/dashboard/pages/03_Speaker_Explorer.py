
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.dashboard.services.speaker_service import (
    get_speaker_explorer_data,
    get_global_speaker_details,
)

from voice_intelligence.dashboard.config import DB_PATH


st.set_page_config(
    page_title="AlgoNet | Speaker Explorer",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ Speaker Explorer")
st.caption("Global and Local Speaker Intelligence")

st.sidebar.title("AlgoNet")
st.sidebar.caption("Dashboard Navigation")
st.sidebar.markdown("Speaker Explorer")

if not DB_PATH.exists():
    st.error("Database not found.")
    st.stop()

try:
    data = get_speaker_explorer_data()
except Exception as exc:
    st.error(f"Failed to load speaker data: {exc}")
    st.stop()


summary = data["summary"]

# =====================================================
# OVERVIEW METRICS
# =====================================================

st.subheader("Speaker Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Global Speakers", summary["global_speakers"])
c2.metric("Local Speakers", summary["local_speakers"])
c3.metric("Memberships", summary["memberships"])
c4.metric("Cross-file Speakers", summary["cross_file_speakers"])

st.divider()

# =====================================================
# GLOBAL SPEAKER DIRECTORY
# =====================================================

st.subheader("Global Speaker Directory")

search = st.text_input(
    "Search Global Speaker",
    placeholder="GLOBAL_SPEAKER_063"
)

global_speakers = data["global_speakers"]

if search:
    global_speakers = [
        item for item in global_speakers
        if search.lower() in item["global_speaker_id"].lower()
    ]

global_speakers = sorted(
    global_speakers,
    key=lambda item: item["total_words"] or 0,
    reverse=True
)

if global_speakers:

    df = pd.DataFrame(global_speakers)

    columns = [
        "global_speaker_id",
        "local_speaker_count",
        "file_count",
        "total_words",
        "mapping_speech_seconds",
        "avg_confidence",
    ]

    st.dataframe(
        df[columns],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # =================================================
    # SPEAKER PROFILE
    # =================================================

    st.subheader("Global Speaker Profile")

    speaker_ids = [
        item["global_speaker_id"]
        for item in global_speakers
    ]

    selected_speaker = st.selectbox(
        "Select a Global Speaker",
        speaker_ids,
        index=0
    )

    details = get_global_speaker_details(selected_speaker)

    if details:

        speaker = details["speaker"]
        memberships = details["memberships"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Words",
            f'{speaker["total_words"]:,}'
        )

        c2.metric(
            "Files",
            speaker["file_count"]
        )

        c3.metric(
            "Local Speakers",
            speaker["local_speaker_count"]
        )

        c4.metric(
            "Speech Duration",
            f'{speaker["mapping_speech_seconds"]:.2f} sec'
        )

        st.write("### Local Speaker Memberships")

        if memberships:

            membership_df = pd.DataFrame(memberships)

            columns = [
                "local_speaker_id",
                "source_file",
                "language",
                "speech_seconds",
                "embedding_count",
                "regular_turn_count",
                "exclusive_turn_count",
            ]

            st.dataframe(
                membership_df[columns],
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No local memberships found.")

        if speaker["file_count"] > 1:
            st.success(
                "This speaker appears across multiple audio files."
            )

else:
    st.info("No matching global speakers found.")

st.divider()

# =====================================================
# LOCAL SPEAKER DIRECTORY
# =====================================================

st.subheader("Local Speaker Directory")

local_df = pd.DataFrame(data["local_speakers"])

if not local_df.empty:

    st.dataframe(
        local_df,
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# UNMAPPED SPEAKERS
# =====================================================

st.divider()

st.subheader("Unmapped Local Speakers")

unmapped = data["unmapped_speakers"]

c1, c2 = st.columns(2)

c1.metric("Unmapped Speakers", len(unmapped))

if unmapped:

    st.warning(
        "Some local speakers have not been assigned to a global identity."
    )

    st.dataframe(
        pd.DataFrame(unmapped),
        use_container_width=True,
        hide_index=True
    )

else:
    st.success("All local speakers are mapped.")

st.caption("AlgoNet Voice Intelligence | Phase 8.3")
