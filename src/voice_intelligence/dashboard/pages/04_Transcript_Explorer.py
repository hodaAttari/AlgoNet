
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.dashboard.services.transcript_service import (
    get_transcript_filter_options,
    get_transcript_explorer_data,
    get_transcript_segment_details,
)


st.set_page_config(
    page_title="AlgoNet | Transcript Explorer",
    page_icon="📝",
    layout="wide",
)

st.title("📝 Transcript Explorer")

st.caption(
    "Explore transcripts, word timestamps and speaker attribution."
)

# ------------------------------------------------------------
# FILTER OPTIONS
# ------------------------------------------------------------

try:
    options = get_transcript_filter_options()

except Exception as exc:
    st.error(f"Could not load transcript filters: {exc}")
    st.stop()


files = options["files"]
speakers = options["speakers"]
statuses = options["alignment_statuses"]


# ------------------------------------------------------------
# FILTER UI
# ------------------------------------------------------------

st.subheader("Search & Filters")

c1, c2 = st.columns(2)

with c1:
    file_options = ["All files"] + [
        item["source_file"] for item in files
    ]

    selected_file = st.selectbox(
        "Audio File",
        file_options,
    )

    search = st.text_input(
        "Search Transcript",
        placeholder="Search a word or phrase...",
    )

with c2:

    speaker_options = [""] + [
        f'{item["speaker_type"]}|{item["speaker_id"]}'
        for item in speakers
    ]

    def format_speaker(value):
        if not value:
            return "All speakers"

        speaker_type, speaker_id = value.split("|", 1)

        return f"{speaker_type.title()}: {speaker_id}"

    selected_speaker = st.selectbox(
        "Speaker",
        speaker_options,
        format_func=format_speaker,
    )

    selected_status = st.selectbox(
        "Alignment Status",
        ["All"] + statuses,
    )


source_file = (
    selected_file
    if selected_file != "All files"
    else None
)

alignment_status = (
    selected_status
    if selected_status != "All"
    else None
)


# ------------------------------------------------------------
# LOAD TRANSCRIPTS
# ------------------------------------------------------------

try:
    result = get_transcript_explorer_data(
        source_file=source_file,
        search=search or None,
        speaker_filter=selected_speaker or None,
        alignment_status=alignment_status,
        limit=500,
        offset=0,
    )

except Exception as exc:
    st.error(f"Could not load transcripts: {exc}")
    st.stop()


total_count = result["total_count"]
page_size = 500

if total_count == 0:
    st.info("No transcript segments match these filters.")
    st.stop()


# ------------------------------------------------------------
# PAGINATION
# ------------------------------------------------------------

total_pages = max(
    1,
    (total_count + page_size - 1) // page_size
)

if total_pages > 1:

    selected_page = st.selectbox(
        "Page",
        list(range(1, total_pages + 1)),
        format_func=lambda p: f"{p} / {total_pages}",
    )

    offset = (selected_page - 1) * page_size

    if offset > 0:
        result = get_transcript_explorer_data(
            source_file=source_file,
            search=search or None,
            speaker_filter=selected_speaker or None,
            alignment_status=alignment_status,
            limit=page_size,
            offset=offset,
        )

segments = result["segments"]


# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------

st.divider()

m1, m2, m3 = st.columns(3)

m1.metric("Matching Segments", f"{total_count:,}")

m2.metric("Loaded Segments", f"{len(segments):,}")

m3.metric(
    "Total Dataset Words",
    f'{options["summary"]["total_words"]:,}'
)

st.caption(
    f"Showing {len(segments)} segments on the selected page."
)

# ------------------------------------------------------------
# SEGMENT TABLE
# ------------------------------------------------------------

st.divider()

st.subheader("Transcript Segments")

segment_df = pd.DataFrame(segments)

display_columns = [
    "source_file",
    "segment_index",
    "start_seconds",
    "end_seconds",
    "word_count",
    "attributed_word_count",
    "text",
]

display_df = segment_df[display_columns].rename(
    columns={
        "source_file": "File",
        "segment_index": "Segment",
        "start_seconds": "Start (s)",
        "end_seconds": "End (s)",
        "word_count": "Words",
        "attributed_word_count": "Attributed",
        "text": "Transcript",
    }
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
)

# ------------------------------------------------------------
# SEGMENT DETAILS
# ------------------------------------------------------------

st.divider()

st.subheader("Segment Details")

segment_map = {
    item["id"]: item
    for item in segments
}

selected_segment_id = st.selectbox(
    "Select Segment",
    list(segment_map.keys()),
    format_func=lambda sid: (
        f'{segment_map[sid]["source_file"]} | '
        f'Segment {segment_map[sid]["segment_index"]} | '
        f'{segment_map[sid]["start_seconds"]:.2f}s - '
        f'{segment_map[sid]["end_seconds"]:.2f}s'
    ),
)

try:
    details = get_transcript_segment_details(
        selected_segment_id,
        speaker_filter=selected_speaker or None,
        alignment_status=alignment_status,
    )

except Exception as exc:
    st.error(f"Could not load segment details: {exc}")
    st.stop()


if details is None:
    st.warning("Segment not found.")
    st.stop()


segment = details["segment"]
words = details["words"]


st.markdown(
    f'**File:** {segment["source_file"]}  '
    f'| **Segment:** {segment["segment_index"]}'
)

st.markdown(
    f'**Time:** {segment["start_seconds"]:.3f}s - '
    f'{segment["end_seconds"]:.3f}s'
)

st.markdown("**Full Transcript**")

st.info(segment["text"])


# ------------------------------------------------------------
# WORD LEVEL ANALYTICS
# ------------------------------------------------------------

st.subheader("Word-Level Details")

if words:

    word_df = pd.DataFrame(words)

    total = len(words)

    attributed = sum(
        1 for item in words
        if item["global_speaker_id"] is not None
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Words", total)

    c2.metric("Attributed", attributed)

    c3.metric("Unassigned", total - attributed)

    columns = [
        "word_index",
        "word",
        "start_seconds",
        "end_seconds",
        "probability",
        "local_speaker_id",
        "global_speaker_id",
        "alignment_status",
        "alignment_score",
    ]

    word_display = word_df[columns].rename(
        columns={
            "word_index": "Index",
            "word": "Word",
            "start_seconds": "Start (s)",
            "end_seconds": "End (s)",
            "probability": "Confidence",
            "local_speaker_id": "Local Speaker",
            "global_speaker_id": "Global Speaker",
            "alignment_status": "Alignment",
            "alignment_score": "Alignment Score",
        }
    )

    st.dataframe(
        word_display.fillna("—"),
        use_container_width=True,
        hide_index=True,
    )

else:
    st.info(
        "No words match the selected speaker/alignment filters."
    )


st.caption(
    "AlgoNet Voice Intelligence | Phase 8.4"
)
