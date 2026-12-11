
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


ROOT = Path(__file__).resolve().parents[4]

REPORT_DIR = ROOT / "reports/evaluation"


st.set_page_config(
    page_title="Quality & Evaluation",
    layout="wide"
)

st.title("Quality & Evaluation")

st.caption(
    "Human-annotated pilot evaluation of "
    "AlgoNet Voice Intelligence."
)

st.warning(
    "These results are based on the pilot dataset "
    "and do not represent the entire corpus."
)


def load_report(filename):

    path = REPORT_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except pd.errors.EmptyDataError:
        return pd.DataFrame()


validation = load_report("gold_validation.csv")

asr = load_report("pilot_asr_metrics.csv")

diarization = load_report(
    "pilot_diarization_metrics.csv"
)

vad = load_report("pilot_vad_metrics.csv")

cpwer = load_report("pilot_cpwer_metrics.csv")

errors = load_report("error_timeline.csv")

shared = load_report("shared_pipeline_errors.csv")


if validation.empty:

    st.error(
        "Evaluation reports not found. "
        "Run the evaluation scripts first."
    )

    st.stop()


# Overview

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Annotated Audio",
    f"{validation['duration_seconds'].sum():.0f}s"
)

c2.metric(
    "Gold Turns",
    int(validation["turn_count"].sum())
)

c3.metric(
    "Evaluated Clips",
    validation["clip_id"].nunique()
)

c4.metric("Evaluation Status", "Pilot")


st.divider()


tabs = st.tabs([
    "ASR",
    "Diarization",
    "VAD",
    "Speaker Attribution",
    "Error Timeline",
    "Validation"
])


# ASR

with tabs[0]:

    st.subheader("ASR Performance")

    if asr.empty:
        st.info("ASR report not available.")

    else:

        chart = asr.melt(
            id_vars=["clip_id"],
            value_vars=["WER", "CER"],
            var_name="metric",
            value_name="error_rate"
        )

        chart["error_rate"] *= 100

        fig = px.bar(
            chart,
            x="clip_id",
            y="error_rate",
            color="metric",
            barmode="group",
            text_auto=".2f"
        )

        fig.update_yaxes(
            title="Error rate (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            asr,
            use_container_width=True,
            hide_index=True
        )


# Diarization

with tabs[1]:

    st.subheader("Diarization Performance")

    if diarization.empty:
        st.info("Diarization report not available.")

    else:

        c1, c2, c3 = st.columns(3)

        turn_type = c1.selectbox(
            "Turn type",
            ["regular", "exclusive"]
        )

        collar = c2.selectbox(
            "Collar",
            sorted(
                diarization["collar"].unique()
            )
        )

        skip_overlap = c3.checkbox(
            "Skip overlap",
            value=False
        )

        filtered = diarization[
            (diarization["turn_type"] == turn_type)
            & (diarization["collar"] == collar)
            & (
                diarization["skip_overlap"]
                == skip_overlap
            )
        ]

        chart = filtered.melt(
            id_vars=["clip_id"],
            value_vars=["DER", "JER"],
            var_name="metric",
            value_name="error_rate"
        )

        chart["error_rate"] *= 100

        fig = px.bar(
            chart,
            x="clip_id",
            y="error_rate",
            color="metric",
            barmode="group",
            text_auto=".2f"
        )

        fig.update_yaxes(
            title="Error rate (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        components = filtered.melt(
            id_vars=["clip_id"],
            value_vars=[
                "missed_speech_seconds",
                "false_alarm_seconds",
                "speaker_confusion_seconds"
            ],
            var_name="error_type",
            value_name="seconds"
        )

        fig = px.bar(
            components,
            x="clip_id",
            y="seconds",
            color="error_type",
            title="Diarization Error Components"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )


# VAD

with tabs[2]:

    st.subheader("Voice Activity Detection")

    if vad.empty:
        st.info("VAD report not available.")

    else:

        chart = vad.melt(
            id_vars=["clip_id"],
            value_vars=[
                "precision",
                "recall",
                "f1"
            ],
            var_name="metric",
            value_name="score"
        )

        chart["score"] *= 100

        fig = px.bar(
            chart,
            x="clip_id",
            y="score",
            color="metric",
            barmode="group",
            text_auto=".2f"
        )

        fig.update_yaxes(
            range=[0, 100],
            title="Score (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            vad,
            use_container_width=True,
            hide_index=True
        )


# Speaker attribution

with tabs[3]:

    st.subheader("Speaker Attribution Quality")

    if cpwer.empty:
        st.info("cpWER report not available.")

    else:

        level = st.selectbox(
            "Speaker level",
            cpwer["speaker_level"].unique()
        )

        filtered = cpwer[
            cpwer["speaker_level"] == level
        ]

        chart = filtered.melt(
            id_vars=["clip_id"],
            value_vars=[
                "cpWER_assigned_only",
                "attribution_penalized_cpWER"
            ],
            var_name="metric",
            value_name="error_rate"
        )

        chart["error_rate"] *= 100

        fig = px.bar(
            chart,
            x="clip_id",
            y="error_rate",
            color="metric",
            barmode="group",
            text_auto=".2f"
        )

        fig.update_yaxes(
            title="Error rate (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Attribution-penalized cpWER is a custom "
            "diagnostic metric, not standard cpWER."
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )


# Error timeline

with tabs[4]:

    st.subheader("Error Timeline")

    if errors.empty:
        st.info("Error timeline not available.")

    else:

        clip_id = st.selectbox(
            "Select clip",
            errors["clip_id"].unique()
        )

        filtered = errors[
            errors["clip_id"] == clip_id
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "ASR Missing Coverage",
            f"{filtered.loc[filtered['asr_missing'], 'duration_seconds'].sum():.2f}s"
        )

        c2.metric(
            "Diarization Missing Coverage",
            f"{filtered.loc[filtered['diarization_missing'], 'duration_seconds'].sum():.2f}s"
        )

        c3.metric(
            "Both Missing",
            f"{filtered.loc[filtered['both_missing'], 'duration_seconds'].sum():.2f}s"
        )

        for folder in ["figures_v2", "figures"]:

            image = (
                REPORT_DIR
                / folder
                / f"{clip_id}_errors.png"
            )

            if image.exists():
                st.image(str(image))
                break

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        if not shared.empty:

            st.subheader("Shared Pipeline Errors")

            st.dataframe(
                shared[shared["clip_id"] == clip_id],
                hide_index=True
            )


# Validation

with tabs[5]:

    st.subheader("Gold Annotation Validation")

    st.dataframe(
        validation,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Structural validation does not guarantee "
        "transcription or speaker identity accuracy."
    )
