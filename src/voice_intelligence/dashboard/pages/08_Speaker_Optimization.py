
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


ROOT = Path(__file__).resolve().parents[4]

REPORT_DIR = ROOT / "reports/optimization"

st.set_page_config(
    page_title="Speaker Optimization",
    layout="wide"
)

st.title("Speaker Matching Optimization")

st.warning(
    "Experimental clustering analysis. "
    "No threshold has been validated as optimal."
)


def load_report(filename):

    path = REPORT_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except pd.errors.EmptyDataError:
        return pd.DataFrame()


sweep = load_report("threshold_sweep.csv")

comparison = load_report(
    "clustering_comparison.csv"
)

stability = load_report(
    "cluster_stability.csv"
)

memberships = load_report(
    "clustering_memberships.csv"
)

positions = load_report(
    "speaker_coordinates.csv"
)

pairs = load_report(
    "all_similarity_pairs.csv"
)


tabs = st.tabs([
    "Threshold Sweep",
    "Clustering Comparison",
    "Cluster Stability",
    "Embedding Space",
    "Similarity Pairs"
])


with tabs[0]:

    if sweep.empty:

        st.info("Threshold sweep report missing.")

    else:

        threshold = st.select_slider(
            "Similarity threshold",
            options=sweep["threshold"].tolist(),
            value=0.90
        )

        row = sweep[
            sweep["threshold"] == threshold
        ].iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Global Clusters",
            int(row["global_speakers"])
        )

        c2.metric(
            "Singletons",
            int(row["singleton_count"])
        )

        c3.metric(
            "Largest Cluster",
            int(row["largest_cluster"])
        )

        c4.metric(
            "Cross-file Members",
            f"{row['cross_file_membership_rate']:.1%}"
        )

        fig = px.line(
            sweep,
            x="threshold",
            y=[
                "global_speakers",
                "singleton_count"
            ],
            markers=True
        )

        fig.add_vline(
            x=threshold,
            line_dash="dash"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            sweep,
            hide_index=True
        )


with tabs[1]:

    st.subheader("Clustering Comparison")

    if comparison.empty:

        st.info("Comparison report missing.")

    else:

        c1, c2 = st.columns(2)

        linkage = c1.selectbox(
            "Linkage",
            comparison["linkage"].unique()
        )

        cannot_link = c2.checkbox(
            "Same-file cannot-link constraint",
            value=True
        )

        filtered = comparison[
            (comparison["linkage"] == linkage)
            & (
                comparison["cannot_link"]
                == cannot_link
            )
        ]

        fig = px.line(
            filtered.sort_values("threshold"),
            x="threshold",
            y="global_speakers",
            markers=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            filtered,
            hide_index=True
        )

        if not memberships.empty:

            selected_threshold = st.selectbox(
                "Inspect memberships",
                sorted(
                    filtered["threshold"].unique()
                )
            )

            selected = memberships[
                (memberships["linkage"] == linkage)
                & (
                    memberships["cannot_link"]
                    == cannot_link
                )
                & (
                    memberships["threshold"]
                    == selected_threshold
                )
                & (
                    memberships["cluster_size"] > 1
                )
            ]

            st.dataframe(
                selected,
                hide_index=True
            )


with tabs[2]:

    st.subheader("Cluster Stability")

    if stability.empty:

        st.info("Stability report missing.")

    else:

        filtered = stability[
            stability["cannot_link"] == True
        ]

        fig = px.line(
            filtered,
            x="threshold",
            y="pairwise_jaccard",
            color="linkage",
            markers=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            stability,
            hide_index=True
        )


with tabs[3]:

    st.subheader("Speaker Embedding Space")

    if positions.empty:

        st.info("Coordinates report missing.")

    else:

        chart = positions.copy()

        chart["cluster"] = chart.apply(
            lambda row:
                "Singleton"
                if row["cluster_size"] == 1
                else f"Cluster {row['cluster_id']}",
            axis=1
        )

        fig = px.scatter(
            chart,
            x="x",
            y="y",
            color="cluster",
            hover_name="local_speaker_id",
            hover_data=["cluster_size"],
            height=700
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "MDS visualization approximates original "
            "embedding distances in two dimensions."
        )


with tabs[4]:

    st.subheader("Cross-file Similarity Candidates")

    if pairs.empty:

        st.info("Similarity report missing.")

    else:

        minimum = st.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.80,
            step=0.01
        )

        filtered = pairs[
            (pairs["same_file"] == False)
            & (pairs["similarity"] >= minimum)
        ].sort_values(
            "similarity",
            ascending=False
        )

        st.metric(
            "Candidate Pairs",
            len(filtered)
        )

        st.dataframe(
            filtered,
            hide_index=True,
            use_container_width=True
        )
