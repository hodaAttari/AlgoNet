import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.dashboard.services.network_service import (
    get_speaker_network_data,
    get_speaker_memberships,
)


st.set_page_config(
    page_title="AlgoNet | Speaker Network",
    page_icon="🕸️",
    layout="wide",
)


# ============================================================
# GRAPH 1: FILE RELATIONSHIP NETWORK
# ============================================================

def build_file_network(files, shared_pairs):

    graph = nx.Graph()

    for item in files:
        graph.add_node(
            item["source_file"],
            **item
        )

    for pair in shared_pairs:

        file_a = pair["file_a"]
        file_b = pair["file_b"]

        if file_a in graph and file_b in graph:
            graph.add_edge(
                file_a,
                file_b,
                **pair
            )

    if not graph.nodes:
        return None

    positions = nx.spring_layout(
        graph,
        seed=42,
        k=0.9,
        iterations=100
    )

    fig = go.Figure()

    # Draw edges
    for source, target, attrs in graph.edges(data=True):

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        count = int(attrs.get("shared_speaker_count", 1))
        speakers = attrs.get("shared_speakers", "")

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    width=1.5 + count * 2,
                    color="#64748b"
                ),
                hovertemplate=(
                    f"{source} ↔ {target}<br>"
                    f"Shared speakers: {count}<br>"
                    f"{speakers}"
                    "<extra></extra>"
                ),
                showlegend=False
            )
        )

    # Draw nodes
    node_x = []
    node_y = []
    node_labels = []
    node_colors = []
    node_sizes = []
    hover_text = []

    for node, attrs in graph.nodes(data=True):

        x, y = positions[node]

        node_x.append(x)
        node_y.append(y)
        node_labels.append(node)

        language = attrs.get("language", "unknown")

        node_colors.append(
            "#38bdf8" if language == "fa" else "#f59e0b"
        )

        words = int(attrs.get("total_words", 0) or 0)

        node_sizes.append(
            max(18, min(42, 14 + words ** 0.5 * 0.35))
        )

        hover_text.append(
            f"<b>{node}</b><br>"
            f"Language: {language}<br>"
            f"Words: {words:,}<br>"
            f"Global speakers: "
            f"{attrs.get('global_speaker_count', 0)}<br>"
            f"Local speakers: "
            f"{attrs.get('local_speaker_count', 0)}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_labels,
            textposition="top center",
            hovertext=hover_text,
            hovertemplate="%{hovertext}<extra></extra>",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=1, color="#e5e7eb"),
                opacity=0.95
            ),
            showlegend=False
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hovermode="closest",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )

    return fig


# ============================================================
# GRAPH 2: SELECTED SPEAKER MEMBERSHIP NETWORK
# ============================================================

def build_speaker_network(speaker_id, memberships):

    graph = nx.Graph()

    graph.add_node(
        speaker_id,
        node_type="speaker"
    )

    for item in memberships:

        source_file = item["source_file"]

        graph.add_node(
            source_file,
            node_type="file"
        )

        graph.add_edge(
            speaker_id,
            source_file,
            words=item.get("total_words", 0),
            speech_seconds=item.get(
                "mapping_speech_seconds", 0
            )
        )

    positions = nx.spring_layout(
        graph,
        seed=42,
        k=1.2,
        iterations=100
    )

    fig = go.Figure()

    # Connections
    for source, target, attrs in graph.edges(data=True):

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=2, color="#64748b"),
                hovertemplate=(
                    f"{target}<br>"
                    f"Words: {int(attrs.get('words', 0)):,}<br>"
                    f"Speech: "
                    f"{float(attrs.get('speech_seconds', 0)):.1f}s"
                    "<extra></extra>"
                ),
                showlegend=False
            )
        )

    # Speaker node
    sx, sy = positions[speaker_id]

    fig.add_trace(
        go.Scatter(
            x=[sx],
            y=[sy],
            mode="markers+text",
            text=[speaker_id],
            textposition="top center",
            marker=dict(
                size=34,
                color="#22c55e",
                line=dict(width=2, color="white")
            ),
            hovertemplate=f"{speaker_id}<extra></extra>",
            showlegend=False
        )
    )

    # File nodes
    file_nodes = [
        node for node in graph.nodes
        if node != speaker_id
    ]

    fig.add_trace(
        go.Scatter(
            x=[positions[node][0] for node in file_nodes],
            y=[positions[node][1] for node in file_nodes],
            mode="markers+text",
            text=file_nodes,
            textposition="top center",
            marker=dict(
                size=25,
                color="#38bdf8",
                line=dict(width=1, color="white")
            ),
            hovertemplate="%{text}<extra></extra>",
            showlegend=False
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )

    return fig


# ============================================================
# LOAD DATA
# ============================================================

st.title("🕸️ Speaker Network")
st.caption(
    "Explore relationships between global speakers "
    "and audio files."
)

try:
    data = get_speaker_network_data()
except Exception as exc:
    st.error(f"Failed to load network data: {exc}")
    st.stop()

summary = data["summary"]
cross_speakers = data["cross_file_speakers"]
shared_pairs = data["shared_file_pairs"]
files = data["file_distribution"]


# ============================================================
# DATASET SUMMARY
# ============================================================

st.subheader("Network Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Global Speakers",
    summary["total_global_speakers"]
)

c2.metric(
    "Cross-file Speakers",
    summary["cross_file_speakers"]
)

c3.metric(
    "Shared File Pairs",
    summary["shared_file_pairs"]
)

c4.metric(
    "Membership Records",
    summary["speaker_file_presence_records"]
)

st.divider()


# ============================================================
# FILE RELATIONSHIP NETWORK
# ============================================================

st.subheader("File Relationship Network")

st.caption(
    "Files are connected when they share one or more "
    "global speakers."
)

max_shared = max(
    [
        int(item["shared_speaker_count"])
        for item in shared_pairs
    ],
    default=1
)

min_shared = st.slider(
    "Minimum shared speakers",
    min_value=1,
    max_value=max(1, max_shared),
    value=1
)

filtered_pairs = [
    item for item in shared_pairs
    if int(item["shared_speaker_count"]) >= min_shared
]

fig = build_file_network(files, filtered_pairs)

if fig is not None:
    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.caption(
    "Blue nodes: Persian files | Orange nodes: Other languages. "
    "Thicker connections indicate more shared speakers."
)

st.divider()


# ============================================================
# CROSS-FILE SPEAKERS
# ============================================================

st.subheader("Cross-file Speakers")

if cross_speakers:

    speaker_df = pd.DataFrame(cross_speakers)

    columns = [
        "global_speaker_id",
        "file_count",
        "total_words",
        "mapping_speech_seconds",
        "exclusive_turn_count",
        "source_files",
    ]

    st.dataframe(
        speaker_df[columns],
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("No cross-file speakers found.")

st.divider()


# ============================================================
# SELECTED SPEAKER
# ============================================================

st.subheader("Speaker Membership Explorer")

if not cross_speakers:

    st.info("No cross-file speaker is available.")

else:

    speaker_options = sorted(
        cross_speakers,
        key=lambda item: item["global_speaker_id"]
    )

    profiles = {
        item["global_speaker_id"]: item
        for item in speaker_options
    }

    selected_speaker = st.selectbox(
        "Select Global Speaker",
        options=list(profiles),
        format_func=lambda sid: (
            f"{sid} "
            f"({profiles[sid]['file_count']} files)"
        )
    )

    profile = profiles[selected_speaker]

    memberships = get_speaker_memberships(
        data,
        selected_speaker
    )

    total_words = sum(
        int(item.get("total_words", 0) or 0)
        for item in memberships
    )

    speech_seconds = sum(
        float(item.get("mapping_speech_seconds", 0) or 0)
        for item in memberships
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Files",
        len(memberships)
    )

    m2.metric(
        "Total Words",
        f"{total_words:,}"
    )

    m3.metric(
        "Mapping Speech Time",
        f"{speech_seconds / 60:.1f} min"
    )

    membership_fig = build_speaker_network(
        selected_speaker,
        memberships
    )

    st.plotly_chart(
        membership_fig,
        use_container_width=True
    )

    membership_df = pd.DataFrame(memberships)

    membership_columns = [
        "source_file",
        "local_speaker_count",
        "total_words",
        "mapping_speech_seconds",
        "exclusive_turn_count",
        "exclusive_speech_seconds",
        "avg_confidence",
    ]

    st.dataframe(
        membership_df[membership_columns],
        use_container_width=True,
        hide_index=True
    )

st.divider()


# ============================================================
# SHARED FILE PAIRS
# ============================================================

st.subheader("Shared File Pairs")

if filtered_pairs:

    pairs_df = pd.DataFrame(filtered_pairs)

    st.dataframe(
        pairs_df[
            [
                "file_a",
                "file_b",
                "shared_speaker_count",
                "shared_speakers",
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

else:
    st.info(
        "No file pairs match the selected threshold."
    )


st.divider()

st.subheader("Dataset File Distribution")

distribution_df = pd.DataFrame(files)

st.dataframe(
    distribution_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "AlgoNet Voice Intelligence | Phase 8.6 | Read-only"
)
