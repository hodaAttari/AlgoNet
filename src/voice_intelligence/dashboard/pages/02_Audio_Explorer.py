import sys
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.dashboard.config import (
    AUDIO_DIR,
    PROJECT_ROOT,
)

from voice_intelligence.dashboard.services.audio_service import (
    get_audio_explorer_data,
    get_audio_file_details,
)

st.set_page_config(
    page_title="AlgoNet | Audio Explorer",
    page_icon="🎧",
    layout="wide",
)

st.title("🎧 Audio Explorer")
st.caption("Explore audio files and their speaker information")

# Initial data

try:
    initial = get_audio_explorer_data()
except Exception as exc:
    st.error(f"Could not load audio data: {exc}")
    st.stop()

# Filters

st.subheader("Search & Filters")

c1, c2, c3, c4 = st.columns([2, 1, 1, 1])

with c1:
    search = st.text_input(
        "Search audio file",
        placeholder="e.g. 18.mp3"
    )

with c2:
    languages = [
        "All"
    ] + [
        item["language"]
        for item in initial["languages"]
        if item["language"]
    ]

    selected_language = st.selectbox(
        "Language",
        languages
    )

with c3:
    sort_options = {
        "File name": "source_file",
        "Duration": "duration",
        "Word count": "words",
        "Speaker count": "speakers",
    }

    sort_label = st.selectbox(
        "Sort by",
        list(sort_options.keys())
    )

with c4:
    descending = st.checkbox(
        "Descending",
        value=False
    )

# Load filtered files

try:
    result = get_audio_explorer_data(
        search=search or None,
        language=(
            selected_language
            if selected_language != "All"
            else None
        ),
        order_by=sort_options[sort_label],
        descending=descending,
    )
except Exception as exc:
    st.error(f"Failed to load audio files: {exc}")
    st.stop()

files = result["files"]

st.divider()

# Dataset metrics

m1, m2 = st.columns(2)

m1.metric("Filtered Files", len(files))
m2.metric("Total Dataset Files", result["total_files"])

if not files:
    st.info("No audio files match the selected filters.")
    st.stop()

# File table

st.subheader("Audio Files")

df = pd.DataFrame(files)

display_columns = [
    "source_file",
    "duration_seconds",
    "language",
    "asr_word_count",
    "asr_segment_count",
    "speaker_count",
    "local_speaker_count",
]

display_df = df[display_columns].rename(columns={
    "source_file": "File",
    "duration_seconds": "Duration (sec)",
    "language": "Language",
    "asr_word_count": "Words",
    "asr_segment_count": "Segments",
    "speaker_count": "Speakers",
    "local_speaker_count": "Local Speakers",
})

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

st.divider()

# File selection

st.subheader("Audio File Details")

selected_file = st.selectbox(
    "Select an audio file",
    [item["source_file"] for item in files]
)

try:
    details = get_audio_file_details(selected_file)
except Exception as exc:
    st.error(f"Failed to load file details: {exc}")
    st.stop()

if details is None:
    st.warning("Selected file was not found.")
    st.stop()

file = details["file"]
speakers = details["speakers"]

# File metrics

duration = file["duration_seconds"] or 0

c1, c2, c3, c4 = st.columns(4)

c1.metric("Duration", f"{duration / 60:.2f} min")
c2.metric("Words", f"{file['asr_word_count']:,}")
c3.metric("Segments", f"{file['asr_segment_count']:,}")
c4.metric("Speakers", file["speaker_count"])

st.divider()

# Audio player

st.subheader("Audio Playback")

audio_path = AUDIO_DIR / Path(selected_file).name

if not audio_path.exists() and file.get("standardized_file"):
    audio_path = PROJECT_ROOT / file["standardized_file"]

if audio_path.exists():
    st.audio(str(audio_path))
else:
    st.warning(f"Audio file not found: {audio_path}")

st.divider()

# Speaker details

st.subheader("Speakers in This File")

if speakers:
    speaker_df = pd.DataFrame(speakers)

    columns = [
        "local_speaker_id",
        "speaker_label",
        "global_speaker_id",
        "total_words",
        "speech_seconds",
        "embedding_count",
    ]

    speaker_df = speaker_df[columns].rename(columns={
        "local_speaker_id": "Local Speaker",
        "speaker_label": "Label",
        "global_speaker_id": "Global Speaker",
        "total_words": "Words",
        "speech_seconds": "Speech Duration (sec)",
        "embedding_count": "Embeddings",
    })

    st.dataframe(
        speaker_df.fillna("—"),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No speaker information available for this file.")

st.caption("AlgoNet Voice Intelligence | Audio Explorer")
