
import sqlite3
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/database/algonet_phase6.db"
AUDIO_DIR = ROOT / "Audio"

WINDOWS_PATH = (
    ROOT / "reports/evaluation/baseline"
    / "baseline_window_statistics.csv"
)

GOLD_DIR = ROOT / "data/gold/annotations"
GOLD_DIR.mkdir(parents=True, exist_ok=True)

TURNS_PATH = GOLD_DIR / "gold_turns.csv"
MANIFEST_PATH = GOLD_DIR / "gold_manifest.csv"

TURN_COLUMNS = [
    "clip_id", "turn_id", "start_seconds",
    "end_seconds", "gold_speaker_id",
    "transcript", "overlap",
    "review_status", "notes"
]

MANIFEST_COLUMNS = [
    "clip_id", "source_file", "start_seconds",
    "end_seconds", "split", "selection_reason",
    "annotation_status"
]


@st.cache_data
def load_windows():
    return pd.read_csv(WINDOWS_PATH)


@st.cache_data
def load_files():
    with sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro", uri=True
    ) as conn:
        return pd.read_sql_query(
            """
            SELECT source_file, duration_seconds
            FROM audio_files
            """,
            conn
        )


@st.cache_data
def extract_audio(source_file, start, end):
    path = AUDIO_DIR / source_file

    result = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-ss", str(start),
            "-i", str(path),
            "-t", str(end - start),
            "-vn",
            "-c:a", "pcm_s16le",
            "-f", "wav", "pipe:1"
        ],
        capture_output=True,
        check=True
    )

    return result.stdout


@st.cache_data
def load_transcript(source_file, start, end):
    with sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro", uri=True
    ) as conn:
        return pd.read_sql_query(
            """
            SELECT
                s.start_seconds,
                s.end_seconds,
                s.text
            FROM transcript_segments s
            JOIN audio_files a
                ON a.id = s.audio_file_id
            WHERE a.source_file = ?
              AND s.start_seconds < ?
              AND s.end_seconds > ?
            ORDER BY s.start_seconds
            """,
            conn,
            params=(source_file, end, start)
        )


def read_csv(path, columns):
    if path.exists() and path.stat().st_size:
        return pd.read_csv(path)

    return pd.DataFrame(columns=columns)


def save_annotations(
    clip_id, source_file, start, end,
    selection_reason, turns
):
    existing = read_csv(TURNS_PATH, TURN_COLUMNS)
    existing = existing[existing["clip_id"] != clip_id]

    rows = turns.copy()
    rows["clip_id"] = clip_id
    rows["turn_id"] = [
        f"{clip_id}_T{i:03d}"
        for i in range(1, len(rows) + 1)
    ]
    rows["review_status"] = "draft_reviewed"

    combined = pd.concat(
        [existing, rows[TURN_COLUMNS]],
        ignore_index=True
    )

    combined.to_csv(
        TURNS_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    manifest = read_csv(
        MANIFEST_PATH, MANIFEST_COLUMNS
    )

    manifest = manifest[
        manifest["clip_id"] != clip_id
    ]

    new_clip = pd.DataFrame([{
        "clip_id": clip_id,
        "source_file": source_file,
        "start_seconds": start,
        "end_seconds": end,
        "split": "pilot",
        "selection_reason": selection_reason,
        "annotation_status": "draft_reviewed"
    }])

    pd.concat(
        [manifest, new_clip],
        ignore_index=True
    ).to_csv(
        MANIFEST_PATH,
        index=False,
        encoding="utf-8-sig"
    )

def calculate_overlap(turns):

    turns = turns.reset_index(drop=True).copy()

    turns["overlap"] = False

    for i in range(len(turns)):
        for j in range(i + 1, len(turns)):

            a = turns.iloc[i]
            b = turns.iloc[j]

            if (
                a["gold_speaker_id"]
                == b["gold_speaker_id"]
            ):
                continue

            overlap = min(
                a["end_seconds"],
                b["end_seconds"]
            ) - max(
                a["start_seconds"],
                b["start_seconds"]
            )

            if overlap > 0:
                turns.loc[i, "overlap"] = True
                turns.loc[j, "overlap"] = True

    return turns
st.set_page_config(
    page_title="AlgoNet Gold Annotation",
    layout="wide"
)

st.title("AlgoNet — Gold Annotation")

st.info(
    "Pilot annotation only. "
    "All timestamps use original audio time."
)

windows = load_windows()
files = load_files()

mode = st.radio(
    "Selection mode",
    ["Difficult windows", "Manual selection"]
)

if mode == "Difficult windows":
    candidates = windows[
        (windows["word_count"] >= 20)
        & (
            windows["end_seconds"]
            > windows["start_seconds"]
        )
    ].sort_values(
        "difficulty_score",
        ascending=False
    ).reset_index(drop=True)

    if candidates.empty:
        st.warning("No eligible windows.")
        st.stop()

    selected = st.selectbox(
        "Select candidate",
        candidates.index,
        format_func=lambda i: (
            f"{candidates.loc[i, 'source_file']} | "
            f"{candidates.loc[i, 'start_seconds']:.0f}"
            f"–{candidates.loc[i, 'end_seconds']:.0f}s"
            f" | Difficulty: "
            f"{candidates.loc[i, 'difficulty_score']:.3f}"
        )
    )

    row = candidates.loc[selected]
    source_file = str(row["source_file"])
    start = float(row["start_seconds"])
    end = float(row["end_seconds"])
    reason = "difficulty_score"

else:
    source_file = st.selectbox(
        "Audio file", files["source_file"]
    )

    duration = float(
        files.loc[
            files["source_file"] == source_file,
            "duration_seconds"
        ].iloc[0]
    )

    start = st.number_input(
        "Start seconds",
        min_value=0.0,
        max_value=duration,
        value=0.0,
        step=1.0,
        key=f"start_{source_file}"
    )

    end = st.number_input(
        "End seconds",
        min_value=0.0,
        max_value=duration,
        value=min(start + 60.0, duration),
        step=1.0,
        key=f"end_{source_file}"
    )

    reason = "manual_pilot"


if not (0 <= start < end):
    st.error("Invalid time interval.")
    st.stop()

if end - start > 120:
    st.error("Select at most 120 seconds.")
    st.stop()

clip_id = (
    f"{Path(source_file).stem}_"
    f"{round(start * 1000)}_"
    f"{round(end * 1000)}"
)

st.subheader(source_file)

st.write(
    f"Original interval: {start:.2f}–{end:.2f}s"
)

if not (AUDIO_DIR / source_file).exists():
    st.error("Audio file not found.")
    st.stop()

try:
    st.audio(
        extract_audio(source_file, start, end),
        format="audio/wav"
    )
except subprocess.CalledProcessError:
    st.error("FFmpeg could not extract the audio.")
    st.stop()

with st.expander("Model transcript — optional draft"):
    st.dataframe(
        load_transcript(source_file, start, end),
        use_container_width=True
    )

st.subheader("Human speaker turns")
st.caption(
    f"Enter player-relative timestamps: "
    f"0 to {end - start:.2f} seconds."
)
existing = read_csv(TURNS_PATH, TURN_COLUMNS)

previous = existing[
    existing["clip_id"] == clip_id
].copy()

editor_columns = [
    "start_seconds", "end_seconds",
    "gold_speaker_id", "transcript",
    "overlap", "notes"
]

if previous.empty:
    initial = pd.DataFrame([{
        "start_seconds": 0.0,
        "end_seconds": min(3.0, end - start),
        "gold_speaker_id": "",
        "transcript": "",
        "overlap": False,
        "notes": ""
    }])
else:
    initial = previous[editor_columns].copy()

    initial["start_seconds"] -= start
    initial["end_seconds"] -= start

    initial["transcript"] = (
        initial["transcript"].fillna("")
    )

    initial["notes"] = (
        initial["notes"].fillna("")
    )

    initial["overlap"] = (
        initial["overlap"]
        .fillna(False)
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )
file_number = Path(source_file).stem

speaker_options = [
    f"REF_F{int(file_number):02d}_{i:02d}"
    for i in range(1, 21)
]

previous_ids = (
    initial["gold_speaker_id"]
    .dropna()
    .astype(str)
    .tolist()
)

speaker_options = list(
    dict.fromkeys(
        speaker_options
        + [s for s in previous_ids if s.strip()]
    )
)
turns = st.data_editor(
    initial,
    num_rows="dynamic",
    use_container_width=True,
    key=f"relative_editor_v2_{clip_id}",
    disabled=["overlap"],
    column_config={
        "start_seconds": st.column_config.NumberColumn(
            format="%.2f"
        ),
        "end_seconds": st.column_config.NumberColumn(
            format="%.2f"
        ),
        "overlap": st.column_config.CheckboxColumn(),
        "gold_speaker_id": st.column_config.SelectboxColumn(
        "Speaker",
        options=speaker_options,
        required=True
        ),
    }
)

confirmed = st.checkbox(
    "I listened to the audio and reviewed these turns."
)

if st.button(
    "Save reviewed draft",
    disabled=not confirmed
):

    turns = turns.copy()

    turns = turns.replace(
        r"^\s*$", pd.NA, regex=True
    )

    turns = turns.dropna(
        subset=[
            "start_seconds",
            "end_seconds",
            "gold_speaker_id",
            "transcript",
            "notes"
        ],
        how="all"
    ).reset_index(drop=True)

    if turns.empty:
        st.error("Add at least one speaker turn.")
        st.stop()

    starts = pd.to_numeric(
        turns["start_seconds"],
        errors="coerce"
    )

    ends = pd.to_numeric(
        turns["end_seconds"],
        errors="coerce"
    )

    errors = []

    for i in range(len(turns)):

        s = starts.iloc[i]
        e = ends.iloc[i]

        speaker = turns.loc[
            i, "gold_speaker_id"
        ]

        if pd.isna(s) or pd.isna(e):
            errors.append(
                f"Row {i+1}: Missing timestamp."
            )

        else:

            if s < 0 or e > end - start:
                errors.append(
                    f"Row {i+1}: Outside clip."
                )

            if s >= e:
                errors.append(
                    f"Row {i+1}: Invalid interval."
                )

        if (
            pd.isna(speaker)
            or not str(speaker).strip()
        ):
            errors.append(
                f"Row {i+1}: Missing speaker ID."
            )

    if errors:

        for error in errors:
            st.error(error)

        st.stop()

    # Convert relative timestamps to original time
    turns["start_seconds"] = starts + start
    turns["end_seconds"] = ends + start

    turns["gold_speaker_id"] = (
        turns["gold_speaker_id"]
        .astype(str)
        .str.strip()
    )

    # Automatically detect overlap
    turns = calculate_overlap(turns)

    turns = turns.sort_values(
        "start_seconds"
    ).reset_index(drop=True)

    save_annotations(
        clip_id,
        source_file,
        start,
        end,
        reason,
        turns
    )

    st.success(
        f"Saved {len(turns)} reviewed turns."
    )

    st.dataframe(
        turns[
            [
                "start_seconds",
                "end_seconds",
                "gold_speaker_id",
                "overlap"
            ]
        ],
        use_container_width=True
    )
