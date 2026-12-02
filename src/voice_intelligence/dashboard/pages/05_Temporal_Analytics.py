
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.dashboard.services.temporal_service import (
    get_temporal_analytics_data
)


st.title("📈 Temporal Analytics Explorer")
st.caption(
    "Explore speech activity, turn duration and speaker transitions."
)

try:
    data = get_temporal_analytics_data()
except Exception as exc:
    st.error(f"Failed to load temporal analytics: {exc}")
    st.stop()


summary = data["summary"]

file_df = pd.DataFrame(data["file_timeline"])
speaker_df = pd.DataFrame(data["speaker_timeline"])
stats_df = pd.DataFrame(data["speaker_turn_statistics"])
transition_df = pd.DataFrame(data["speaker_transitions"])
turn_df = pd.DataFrame(data["turn_durations"])


def convert_numeric(df, columns):
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )
    return df


file_df = convert_numeric(
    file_df,
    [
        "bin_index", "start_seconds", "end_seconds",
        "speech_seconds", "turn_count",
        "active_speaker_count", "total_words",
        "attributed_words", "unassigned_words"
    ]
)

speaker_df = convert_numeric(
    speaker_df,
    [
        "bin_index", "start_seconds", "end_seconds",
        "speech_seconds", "turn_count", "word_count",
        "attributed_words"
    ]
)

stats_df = convert_numeric(
    stats_df,
    [
        "turn_count", "total_speech_seconds",
        "average_turn_seconds", "longest_turn_seconds",
        "first_speech_seconds", "last_speech_seconds"
    ]
)

transition_df = convert_numeric(
    transition_df,
    ["transition_count", "average_gap_seconds"]
)

turn_df = convert_numeric(
    turn_df,
    [
        "start_seconds", "end_seconds",
        "duration_seconds"
    ]
)

# ============================================================
# FILTERS
# ============================================================

st.subheader("Search & Filters")

files = sorted(
    file_df["source_file"].dropna().unique().tolist()
)

speakers = sorted(
    stats_df["global_speaker_id"].dropna().unique().tolist()
)

c1, c2 = st.columns(2)

with c1:
    selected_file = st.selectbox(
        "Audio File",
        ["All files"] + files
    )

with c2:
    selected_speaker = st.selectbox(
        "Global Speaker",
        ["All speakers"] + speakers
    )

# ============================================================
# FILTER DATA
# ============================================================

filtered_file = file_df.copy()
filtered_speaker = speaker_df.copy()
filtered_stats = stats_df.copy()
filtered_transitions = transition_df.copy()
filtered_turns = turn_df.copy()

if selected_file != "All files":

    filtered_file = filtered_file[
        filtered_file["source_file"] == selected_file
    ]

    filtered_speaker = filtered_speaker[
        filtered_speaker["source_file"] == selected_file
    ]

    filtered_stats = filtered_stats[
        filtered_stats["source_file"] == selected_file
    ]

    filtered_transitions = filtered_transitions[
        filtered_transitions["source_file"] == selected_file
    ]

    filtered_turns = filtered_turns[
        filtered_turns["source_file"] == selected_file
    ]

if selected_speaker != "All speakers":

    filtered_speaker = filtered_speaker[
        filtered_speaker["global_speaker_id"]
        == selected_speaker
    ]

    filtered_stats = filtered_stats[
        filtered_stats["global_speaker_id"]
        == selected_speaker
    ]

    filtered_turns = filtered_turns[
        filtered_turns["global_speaker_id"]
        == selected_speaker
    ]

    local_ids = set(
        filtered_turns["local_speaker_id"].dropna()
    )

    filtered_transitions = filtered_transitions[
        filtered_transitions["from_local_speaker"].isin(local_ids)
        | filtered_transitions["to_local_speaker"].isin(local_ids)
    ]

# ============================================================
# OVERVIEW
# ============================================================

st.divider()
st.subheader("Temporal Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Audio Files", summary["files"])
c2.metric(
    "Exclusive Turns",
    f'{summary["exclusive_turns"]:,}'
)
c3.metric(
    "Speaker Switches",
    f'{summary["speaker_switches"]:,}'
)
c4.metric(
    "Timeline Bins",
    f'{summary["timeline_bins"]:,}'
)

st.caption(
    f'Bin size: {summary["bin_size_seconds"]} seconds'
)

# ============================================================
# 1. SPEECH ACTIVITY TIMELINE
# ============================================================

st.divider()
st.subheader("1. Speech Activity Timeline")

if selected_file != "All files":

    if selected_speaker == "All speakers":

        timeline = filtered_file.groupby(
            "start_seconds", as_index=True
        )["speech_seconds"].sum()

        if not timeline.empty:
            st.area_chart(
                timeline,
                x_label="Time (seconds)",
                y_label="Speech seconds"
            )
        else:
            st.info("No timeline data available.")

    else:

        timeline = filtered_speaker.pivot_table(
            index="start_seconds",
            columns="local_speaker_id",
            values="speech_seconds",
            aggfunc="sum"
        ).fillna(0).sort_index()

        if not timeline.empty:
            st.area_chart(
                timeline,
                x_label="Time (seconds)",
                y_label="Speech seconds"
            )
        else:
            st.info("No speaker timeline available.")

else:

    if selected_speaker == "All speakers":

        activity = filtered_file.groupby(
            "source_file"
        )["speech_seconds"].sum().sort_values(
            ascending=False
        )

    else:

        activity = filtered_turns.groupby(
            "source_file"
        )["duration_seconds"].sum().sort_values(
            ascending=False
        )

    if not activity.empty:
        st.bar_chart(
            activity,
            x_label="Audio File",
            y_label="Total Speech Seconds"
        )
    else:
        st.info("No speech activity available.")

# ============================================================
# 2. TURN DURATION DISTRIBUTION
# ============================================================

st.divider()
st.subheader("2. Turn Duration Distribution")

durations = filtered_turns[
    "duration_seconds"
].dropna()

durations = durations[durations >= 0]

if not durations.empty:

    bins = [
        0, 1, 2, 3, 5, 10, 15, 30, 60, float("inf")
    ]

    labels = [
        "0–1", "1–2", "2–3", "3–5",
        "5–10", "10–15", "15–30",
        "30–60", ">60"
    ]

    buckets = pd.cut(
        durations,
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    histogram = buckets.value_counts(
        sort=False
    )

    st.bar_chart(
        histogram,
        x_label="Duration (seconds)",
        y_label="Turn Count"
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Median", f"{durations.median():.2f}s")
    c2.metric("P90", f"{durations.quantile(.90):.2f}s")
    c3.metric("P95", f"{durations.quantile(.95):.2f}s")
    c4.metric("P99", f"{durations.quantile(.99):.2f}s")
    c5.metric("Maximum", f"{durations.max():.2f}s")

    c1, c2, c3 = st.columns(3)

    c1.metric("Above 10s", int((durations > 10).sum()))
    c2.metric("Above 30s", int((durations > 30).sum()))
    c3.metric("Above 60s", int((durations > 60).sum()))

else:
    st.info("No turn duration data available.")

# ============================================================
# 3. SPEAKER ACTIVITY
# ============================================================

st.divider()
st.subheader("3. Speaker Activity Analysis")

if not filtered_stats.empty:

    activity = filtered_stats.sort_values(
        "total_speech_seconds",
        ascending=False
    )

    chart_data = activity[
        ["local_speaker_id", "total_speech_seconds"]
    ].set_index("local_speaker_id").head(20)

    st.bar_chart(
        chart_data,
        x_label="Local Speaker",
        y_label="Speech Seconds"
    )

    display_columns = [
        "source_file",
        "local_speaker_id",
        "global_speaker_id",
        "turn_count",
        "total_speech_seconds",
        "average_turn_seconds",
        "longest_turn_seconds"
    ]

    st.dataframe(
        activity[display_columns],
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("No speaker activity available.")

# ============================================================
# 4. SPEAKER TRANSITIONS
# ============================================================

st.divider()
st.subheader("4. Speaker Transition Analysis")

if not filtered_transitions.empty:

    transitions = filtered_transitions.copy()

    transitions["transition"] = (
        transitions["from_local_speaker"]
        + " → "
        + transitions["to_local_speaker"]
    )

    transitions = transitions.sort_values(
        "transition_count",
        ascending=False
    )

    chart_data = transitions[
        ["transition", "transition_count"]
    ].set_index("transition").head(15)

    st.bar_chart(
        chart_data,
        x_label="Speaker Transition",
        y_label="Transition Count"
    )

    st.dataframe(
        transitions[
            [
                "source_file",
                "from_local_speaker",
                "to_local_speaker",
                "transition_count",
                "average_gap_seconds"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("No speaker transitions available.")

st.divider()

st.caption(
    "AlgoNet Voice Intelligence | Phase 8.5 | Read-only Analytics"
)
