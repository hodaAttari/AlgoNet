
from pathlib import Path
import subprocess
import plotly.graph_objects as go
from plotly.colors import qualitative
import pandas as pd
import streamlit as st


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[4]

AUDIO_DIR = (ROOT / "Audio").resolve()
DATA = ROOT / "data/nlp"


# =========================================================
# STREAMLIT CONFIG
# =========================================================

st.set_page_config(
    page_title="Conversation Explorer",
    layout="wide"
)


# =========================================================
# AUDIO EXTRACTION
# =========================================================

@st.cache_data(show_spinner=False)
def extract_audio(source_file, start, end):

    path = (AUDIO_DIR / source_file).resolve()

    if not path.is_relative_to(AUDIO_DIR):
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


# =========================================================
# OVERLAP DETECTION
# =========================================================

def detect_overlaps(turns):

    turns = turns.copy()

    turns["has_overlap"] = False
    turns["overlap_with_known_speaker"] = False
    turns["overlap_with_unassigned"] = False

    MIN_OVERLAP = 0.05

    for _, group in turns.groupby("source_file"):

        ordered = group.sort_values("start_seconds")

        active = []

        for idx, row in ordered.iterrows():

            start = row["start_seconds"]

            active = [
                other_idx
                for other_idx in active
                if turns.at[other_idx, "end_seconds"] > start
            ]

            current_speaker = row["local_speaker_id"]

            for other_idx in active:

                other = turns.loc[other_idx]

                overlap_duration = (
                    min(row["end_seconds"], other["end_seconds"])
                    - max(row["start_seconds"], other["start_seconds"])
                )

                if overlap_duration <= MIN_OVERLAP:
                    continue

                other_speaker = other["local_speaker_id"]

                # Ignore overlapping turns from the same speaker.
                if (
                    current_speaker
                    and other_speaker
                    and current_speaker == other_speaker
                ):
                    continue

                # Ignore overlap between two unassigned spans.
                if not current_speaker and not other_speaker:
                    continue

                turns.at[idx, "has_overlap"] = True
                turns.at[other_idx, "has_overlap"] = True

                if other_speaker:
                    turns.at[idx, "overlap_with_known_speaker"] = True
                else:
                    turns.at[idx, "overlap_with_unassigned"] = True

                if current_speaker:
                    turns.at[other_idx, "overlap_with_known_speaker"] = True
                else:
                    turns.at[other_idx, "overlap_with_unassigned"] = True

            active.append(idx)

    return turns


# =========================================================
# LOAD DATA
# =========================================================

st.title("Conversation Explorer")

path = DATA / "reconstructed_turns.csv"

if not path.exists():

    st.error(
        "Run conversation reconstruction first."
    )

    st.stop()


turns = pd.read_csv(
    path,
    keep_default_na=False
)

required_columns = [
    "source_file",
    "start_seconds",
    "end_seconds",
    "local_speaker_id",
    "text"
]

missing_columns = [
    col for col in required_columns
    if col not in turns.columns
]

if missing_columns:

    st.error(
        f"Missing columns: {missing_columns}"
    )

    st.stop()


# =========================================================
# DATA PREPARATION
# =========================================================

turns["start_seconds"] = pd.to_numeric(
    turns["start_seconds"],
    errors="coerce"
)

turns["end_seconds"] = pd.to_numeric(
    turns["end_seconds"],
    errors="coerce"
)

turns = turns.dropna(
    subset=["start_seconds", "end_seconds"]
).copy()

turns["local_speaker_id"] = (
    turns["local_speaker_id"].astype(str)
)

if "global_speaker_id" not in turns.columns:
    turns["global_speaker_id"] = ""

if "turn_id" not in turns.columns:
    turns["turn_id"] = range(1, len(turns) + 1)

if "word_count" not in turns.columns:
    turns["word_count"] = (
        turns["text"].astype(str).str.split().str.len()
    )

turns["word_count"] = pd.to_numeric(
    turns["word_count"],
    errors="coerce"
).fillna(0)

if "mean_probability" not in turns.columns:
    turns["mean_probability"] = float("nan")

turns["mean_probability"] = pd.to_numeric(
    turns["mean_probability"],
    errors="coerce"
)

# Calculate overlap information.
overlap_columns = [
    "has_overlap",
    "overlap_with_known_speaker",
    "overlap_with_unassigned",
    "overlap_with_assigned_speaker",
    "is_unassigned",
]

for col in overlap_columns:
    if col not in turns.columns:
        turns[col] = False

    turns[col] = (
        turns[col]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )


# =========================================================
# FILTERS
# =========================================================

files = sorted(
    turns["source_file"].unique()
)

source_file = st.selectbox(
    "Recording",
    files
)

selected = turns[
    turns["source_file"] == source_file
].copy()


speakers = sorted(
    speaker
    for speaker in selected["local_speaker_id"].unique()
    if speaker
)

speaker = st.selectbox(
    "Speaker",
    ["All speakers", "Unassigned"] + speakers
)


if speaker == "Unassigned":

    selected = selected[
        selected["local_speaker_id"] == ""
    ]

elif speaker != "All speakers":

    selected = selected[
        selected["local_speaker_id"] == speaker
    ]


query = st.text_input(
    "Filter conversation text"
)

if query.strip():

    selected = selected[
        selected["text"].astype(str).str.contains(
            query,
            case=False,
            regex=False
        )
    ]


selected = selected.sort_values(
    ["start_seconds", "end_seconds"]
)


# =========================================================
# SUMMARY METRICS
# =========================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Turns / Spans",
    len(selected)
)

c2.metric(
    "Words",
    int(selected["word_count"].sum())
)

c3.metric(
    "Speakers",
    selected.loc[
        selected["local_speaker_id"] != "",
        "local_speaker_id"
    ].nunique()
)

c4.metric(
    "Overlapping Turns",
    int(selected["has_overlap"].sum())
)


# =========================================================
# INTERACTIVE CONVERSATION TIMELINE
# =========================================================

st.subheader("Interactive Conversation Timeline")

st.caption(
    "Explore speaker turns, overlapping speech, "
    "and conversation timing."
)

show_unassigned = st.checkbox(
    "Show unassigned speech",
    value=True
)

timeline_data = selected.copy()

timeline_data["turn_id"] = (
    timeline_data["turn_id"].astype(str)
)

timeline_data["timeline_speaker"] = (
    timeline_data["local_speaker_id"]
    .replace("", "UNASSIGNED")
)

timeline_data["duration_seconds"] = (
    timeline_data["end_seconds"]
    - timeline_data["start_seconds"]
)

if not show_unassigned:

    timeline_data = timeline_data[
        timeline_data["local_speaker_id"] != ""
    ]

timeline_data = timeline_data[
    timeline_data["duration_seconds"] > 0
].copy()

if timeline_data.empty:

    st.info("No turns available for this selection.")

else:

    speaker_order = sorted(
        timeline_data["timeline_speaker"].unique()
    )

    palette = qualitative.Dark24

    fig = go.Figure()

    for index, speaker_name in enumerate(speaker_order):

        group = timeline_data[
            timeline_data["timeline_speaker"] == speaker_name
        ].copy()

        color = (
            "#888888"
            if speaker_name == "UNASSIGNED"
            else palette[index % len(palette)]
        )

        customdata = group[
            [
                "turn_id",
                "start_seconds",
                "end_seconds",
                "text",
                "global_speaker_id"
            ]
        ].astype(str).to_numpy()

        overlap_flags = group[
            "has_overlap"
        ].tolist()

        line_colors = [
            "#FF4B4B" if flag else "rgba(255,255,255,0.4)"
            for flag in overlap_flags
        ]

        fig.add_trace(
            go.Bar(
                x=group["duration_seconds"],
                base=group["start_seconds"],
                y=[speaker_name] * len(group),
                orientation="h",
                name=speaker_name,
                customdata=customdata,
                marker=dict(
                    color=color,
                    line=dict(
                        color=line_colors,
                        width=1.5
                    )
                ),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Turn: %{customdata[0]}<br>"
                    "Start: %{customdata[1]}s<br>"
                    "End: %{customdata[2]}s<br>"
                    "Text: %{customdata[3]}<br>"
                    "Global Speaker: %{customdata[4]}"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        title=f"Speaker Timeline — {source_file}",
        height=max(450, len(speaker_order) * 55 + 150),
        barmode="overlay",
        clickmode="event+select",
        hovermode="closest",
        xaxis_title="Recording Time (seconds)",
        yaxis_title="Speaker",
        legend_title="Speakers",
        margin=dict(l=20, r=20, t=60, b=40),
        showlegend=True
    )

    fig.update_xaxes(
        rangeslider_visible=True,
        showgrid=True
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=speaker_order,
        autorange="reversed"
    )

    st.caption(
        "Red borders indicate turns marked as overlapping."
    )

    chart_event = st.plotly_chart(
        fig,
        use_container_width=True,
        key="conversation_timeline",
        on_select="rerun",
        selection_mode="points"
    )

    # ---------------------------------------------
    # GET CLICKED TURN
    # ---------------------------------------------

    if chart_event and chart_event.selection.points:

        point = chart_event.selection.points[-1]

        custom = point.get("customdata")

        if custom is not None:

            if isinstance(custom, (list, tuple)):
                clicked_id = str(custom[0])
            else:
                clicked_id = str(custom)

            st.session_state[
                "timeline_selected_turn_id"
            ] = clicked_id

    # ---------------------------------------------
    # MANUAL SELECTION FALLBACK
    # ---------------------------------------------

    turn_labels = {}

    for row in timeline_data.itertuples(index=False):

        label = (
            f"{row.start_seconds:.2f}s | "
            f"{row.timeline_speaker} | "
            f"{str(row.text)[:65]}"
        )

        turn_labels[row.turn_id] = label

    manual_turn = st.selectbox(
        "Or select a turn manually",
        options=[""] + list(turn_labels.keys()),
        format_func=lambda value: (
            "Choose a conversation turn..."
            if value == ""
            else turn_labels[value]
        ),
        key="timeline_manual_turn"
    )

    selected_turn_id = (
        manual_turn
        or st.session_state.get(
            "timeline_selected_turn_id"
        )
    )

    # ---------------------------------------------
    # SELECTED TURN DETAILS + AUDIO
    # ---------------------------------------------

    if selected_turn_id:

        matched = timeline_data[
            timeline_data["turn_id"].astype(str)
            == str(selected_turn_id)
        ]

        if not matched.empty:

            row = matched.iloc[0]

            st.divider()

            st.subheader("Selected Conversation Turn")

            st.markdown(
                f"**Speaker:** {row['timeline_speaker']}"
            )

            st.caption(
                f"{row['start_seconds']:.2f}s - "
                f"{row['end_seconds']:.2f}s"
                f" | Duration: {row['duration_seconds']:.2f}s"
            )

            st.write(row["text"])

            if row["has_overlap"]:
                st.warning("Overlapping speech detected.")

            if row["global_speaker_id"]:
                st.caption(
                    f"Global identity: {row['global_speaker_id']}"
                )

            try:

                audio = extract_audio(
                    row["source_file"],
                    row["start_seconds"],
                    row["end_seconds"]
                )

                st.audio(
                    audio,
                    format="audio/wav"
                )

            except Exception as exc:

                st.error(
                    f"Audio unavailable: {exc}"
                )

        else:

            st.info(
                "Selected turn is no longer available "
                "under the current filters."
            )

    else:

        st.info(
            "Click a timeline segment or select a turn "
            "manually to inspect its transcript and audio."
        )

st.divider()


# =========================================================
# TURN DISPLAY
# =========================================================

limit = st.slider(
    "Maximum displayed turns",
    min_value=10,
    max_value=200,
    value=50,
    step=10
)


for row in selected.head(limit).itertuples(index=False):

    label = (
        row.local_speaker_id
        if row.local_speaker_id
        else "UNASSIGNED"
    )

    with st.container(border=True):

        # ---------------------------------------------
        # SPEAKER
        # ---------------------------------------------

        st.markdown(
            f"### {label}"
        )

        # ---------------------------------------------
        # METADATA
        # ---------------------------------------------

        probability = row.mean_probability

        probability_text = (
            f"{probability:.3f}"
            if pd.notna(probability)
            else "N/A"
        )

        st.caption(
            f"{row.start_seconds:.2f}"
            f" - {row.end_seconds:.2f}s"
            f" | {int(row.word_count)} words"
            f" | ASR: {probability_text}"
        )

        # ---------------------------------------------
        # TRANSCRIPT
        # ---------------------------------------------

        st.text(row.text)

        # ---------------------------------------------
        # OVERLAP INFORMATION
        # ---------------------------------------------

        if row.has_overlap:

            st.warning(
                "Overlapping speech detected."
            )

            if row.overlap_with_known_speaker:

                st.caption(
                    "Overlaps with another identified speaker."
                )

            if row.overlap_with_unassigned:

                st.caption(
                    "Overlaps with an unassigned speech span."
                )

        # ---------------------------------------------
        # AUDIO PLAYER
        # ---------------------------------------------

        if st.button(
            "Listen to this turn",
            key=f"play_{row.turn_id}"
        ):

            st.session_state["active_audio_turn"] = (
                row.turn_id
            )

        if (
            st.session_state.get("active_audio_turn")
            == row.turn_id
        ):

            try:

                audio = extract_audio(
                    row.source_file,
                    row.start_seconds,
                    row.end_seconds
                )

                st.audio(
                    audio,
                    format="audio/wav"
                )

            except Exception as exc:

                st.error(
                    f"Audio unavailable: {exc}"
                )

        # ---------------------------------------------
        # SPEAKER ATTRIBUTION
        # ---------------------------------------------

        if not row.local_speaker_id:

            st.caption(
                "Speaker attribution unavailable."
            )

        if row.global_speaker_id:

            st.caption(
                f"Estimated identity: {row.global_speaker_id}"
            )


# =========================================================
# FOOTER
# =========================================================

st.caption(
    "Reconstructed turns are model estimates, "
    "not verified human transcripts."
)
