<div align="center">

# 🎙️ AlgoNet

### Voice Intelligence & Speaker Analytics

**An end-to-end audio intelligence pipeline for transcription, speaker
diarization, cross-file speaker identification, word-level attribution,
and interactive analytics.**

[![Python](https://img.shields.io/badge/Python-Backend-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![Phase](https://img.shields.io/badge/Current%20Milestone-Phase%208%20Complete-2E8B57)](#project-progress)

[Overview](#overview) · [Pipeline](#pipeline) · [Dashboard](#dashboard)
· [Architecture](#architecture) · [Setup](#getting-started) ·
[Screenshots](#screenshots)

</div>

------------------------------------------------------------------------

## Overview

AlgoNet is a voice-intelligence project that transforms audio recordings
into structured, speaker-aware data. It combines automatic speech
recognition (ASR), speaker diarization, cross-file speaker matching, and
word-level speaker attribution. The resulting data is stored in SQLite
and explored through a multi-page Streamlit dashboard.

The dashboard is designed for **inspection and analysis**: users can
explore recordings, inspect speaker identities and memberships, search
transcripts, examine word timestamps and alignment confidence, and
investigate temporal activity and cross-file speaker relationships.

## At a Glance

| Dataset / system metric       |            Current result |
|-------------------------------|--------------------------:|
| Audio files                   |                    **21** |
| Total audio duration          |            **4.48 hours** |
| Languages                     | **20 Persian · 1 German** |
| Transcript words              |                **21,068** |
| Transcript segments           |                 **3,915** |
| Local speakers                |                    **76** |
| Global speakers               |                    **68** |
| Speaker memberships           |                    **75** |
| Cross-file speakers           |                     **4** |
| Words attributed to a speaker |                **19,596** |
| Unassigned words              |                 **1,472** |
| Word-level assignment rate    |                **93.01%** |

*These figures describe the dataset used for the Phase 8 dashboard
validation.*

## Pipeline

The project is organized as a sequence of processing and analytics
stages:

``` mermaid
flowchart TD
    A[Audio recordings] --> B[Automatic Speech Recognition]
    A --> C[Speaker Diarization]
    B --> D[Transcript segments and words]
    C --> E[Local speaker turns]
    E --> F[Cross-file Speaker Matching]
    F --> G[Global speaker identities]
    D --> H[Word-level Speaker Alignment]
    G --> H
    H --> I[(SQLite database)]
    I --> J[Analytics and timeline artifacts]
    J --> K[Streamlit Voice Intelligence Dashboard]
    I --> K
```

### Processing stages

| Stage            | Method / component                                              | Purpose                                                       |
|------------------|-----------------------------------------------------------------|---------------------------------------------------------------|
| ASR              | Faster-Whisper (`large-v3`)                                     | Generate transcript segments and word-level timestamps        |
| Diarization      | `pyannote/speaker-diarization-community-1`                      | Detect local speakers and their speech turns                  |
| Speaker matching | ECAPA-TDNN + constrained complete-link agglomerative clustering | Match speaker identities across recordings                    |
| Alignment        | Exclusive speaker turns                                         | Attribute transcript words to speakers using temporal overlap |
| Analytics        | SQLite + JSON/CSV artifacts                                     | Produce speaker, temporal, and cross-file analytics           |
| Exploration      | Streamlit, Pandas, Plotly, NetworkX                             | Inspect the processed dataset interactively                   |

The validated alignment configuration used `min_coverage = 0.5` and
`min_margin = 0.15`. The speaker-matching run used a clustering
threshold of `0.9`.

## Dashboard

The Streamlit application contains the following pages:

| Page                    | What it provides                                                                                                    |
|-------------------------|---------------------------------------------------------------------------------------------------------------------|
| **Overview**            | Dataset KPIs, language distribution, top global speakers, alignment status, processing pipeline, and dataset health |
| **Audio Explorer**      | Search and filter audio files, inspect recording metadata, and explore local speakers associated with a file        |
| **Speaker Explorer**    | Browse global and local speakers, inspect memberships, and review cross-file identities                             |
| **Transcript Explorer** | Search transcript text, filter by file, speaker, and alignment status, and inspect segment and word-level details   |
| **Temporal Analytics**  | Explore speech activity timelines, turn-duration statistics, speaker activity, and speaker transitions              |
| **Speaker Network**     | Explore cross-file speaker relationships and shared-speaker connections                                             |

### Read-only data access

The dashboard reads the existing SQLite database and Phase 7 analytics
outputs. It is an exploration layer; opening dashboard pages does not
re-run ASR, diarization, speaker matching, or analytics generation.

## Architecture

The dashboard follows a layered structure that separates presentation,
business logic, and data access.

``` text
src/
└── voice_intelligence/
    └── dashboard/
        ├── app.py
        ├── config.py
        ├── data/
        │   ├── connection.py
        │   └── repositories/
        │       ├── audio_repository.py
        │       ├── speaker_repository.py
        │       ├── transcript_repository.py
        │       ├── processing_repository.py
        │       └── analytics_repository.py
        ├── services/
        │   ├── overview_service.py
        │   ├── audio_service.py
        │   ├── speaker_service.py
        │   ├── transcript_service.py
        │   ├── temporal_service.py
        │   └── network_service.py
        └── pages/
            ├── 02_Audio_Explorer.py
            ├── 03_Speaker_Explorer.py
            ├── 04_Transcript_Explorer.py
            ├── 05_Temporal_Analytics.py
            └── 06_Speaker_Network.py
```

- **Presentation layer:** Streamlit application and page components.
- **Service layer:** Coordinates dashboard use cases and prepares data
  for display.
- **Repository layer:** Encapsulates SQLite queries and analytics-file
  access.
- **Configuration layer:** Centralizes database and analytics paths.

## Technology Stack

- **Language:** Python
- **Dashboard:** Streamlit
- **Data access:** SQLite
- **Data handling:** Pandas
- **Visualizations:** Plotly
- **Speaker network analysis:** NetworkX
- **Speech recognition:** Faster-Whisper
- **Speaker diarization:** pyannote.audio
- **Speaker embeddings / matching:** ECAPA-TDNN

## Getting Started

### 1. Clone the repository

``` bash
git clone https://github.com/hodaAttari/AlgoNet.git
cd AlgoNet
```

### 2. Create an environment and install dependencies

``` bash
python -m venv .venv
```

Activate the environment:

``` bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

``` bash
python -m pip install -r requirements.txt
```

### 3. Provide the local data assets

The dashboard expects the Phase 6 SQLite database at:

``` text
data/database/algonet_phase6.db
```

The database is a local data artifact and is **not included in this
repository**. Place your prepared database at the path above before
starting the dashboard.

If the database is stored elsewhere, set `ALGONET_DB_PATH` to its
absolute path.

``` bash
# macOS / Linux
export ALGONET_DB_PATH="/absolute/path/to/algonet_phase6.db"

# Windows PowerShell
$env:ALGONET_DB_PATH = "C:\path\to\algonet_phase6.db"
```

The Temporal Analytics and Speaker Network pages also use the existing
Phase 7 analytics artifacts under:

``` text
reports/analytics/
```

Make sure those generated analytics files are available in the expected
directory.

### 4. Run the dashboard

``` bash
streamlit run src/voice_intelligence/dashboard/app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`)
that can be opened in a browser.


## Screenshots

All screenshots below are captured from the running AlgoNet dashboard.

### Overview Dashboard

<p align="center">
  <img src="docs/screenshots/01-overview-dashboard.png" alt="AlgoNet Overview Dashboard" width="100%">
</p>

<p align="center"><em>Dataset KPIs, audio statistics, and speaker attribution overview.</em></p>

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/02-overview-distributions.png" alt="Language Distribution and Global Speakers" width="100%">
      <p align="center"><em>Language distribution and top global speakers.</em></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/03-alignment-and-pipeline.png" alt="Alignment Status and Processing Pipeline" width="100%">
      <p align="center"><em>Speaker alignment and processing pipeline.</em></p>
    </td>
  </tr>
  <tr>
    <td colspan="2">
      <img src="docs/screenshots/04-dataset-health.png" alt="Dataset Health" width="100%">
      <p align="center"><em>Dataset health and speaker mapping statistics.</em></p>
    </td>
  </tr>
</table>

### Transcript Explorer

<p align="center">
  <img src="docs/screenshots/05-transcript-explorer-filters.png" alt="Transcript Explorer Filters" width="100%">
</p>

<p align="center"><em>Search, filtering, and transcript exploration.</em></p>

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/06-transcript-segments.png" alt="Transcript Segments" width="100%">
      <p align="center"><em>Transcript segments and timestamps.</em></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/07-segment-details.png" alt="Segment Details" width="100%">
      <p align="center"><em>Selected segment and full transcript.</em></p>
    </td>
  </tr>
  <tr>
    <td colspan="2">
      <img src="docs/screenshots/08-word-level-details.png" alt="Word Level Details" width="100%">
      <p align="center"><em>Word timestamps, confidence, speaker attribution, and alignment status.</em></p>
    </td>
  </tr>
</table>

### Speaker Network

The Speaker Network module provides interactive visualizations
for exploring speaker identities and relationships across
multiple audio recordings.

#### Network Overview

<p align="center">
  <img src="docs/screenshots/09-speaker-network-overview.png"
       alt="Speaker Network Overview" width="100%">
</p>

<p align="center">
  <em>Global speaker statistics and cross-file speaker analysis.</em>
</p>

#### File Relationship Network

<p align="center">
  <img src="docs/screenshots/10-file-relationship-network.png"
       alt="File Relationship Network" width="100%">
</p>

<p align="center">
  <em>Interactive graph showing relationships between audio files
  based on shared global speaker identities.</em>
</p>

#### Speaker Membership Explorer

<p align="center">
  <img src="docs/screenshots/11-speaker-membership-explorer.png"
       alt="Speaker Membership Explorer" width="100%">
</p>

<p align="center">
  <em>Exploring global speaker memberships and their associated
  audio recordings.</em>
</p>

## Validation

The Phase 8 dashboard integration was validated against the project
database and existing analytics outputs.

- Python syntax validation completed for the dashboard modules.
- Dashboard repository and service checks passed.
- Transcript filters and word-level detail retrieval were tested against
  the database.
- Temporal analytics were checked against the existing Phase 7 outputs.
- Database integrity check returned `ok`.
- The dashboard was validated with 21 audio files, 68 global speakers,
  76 local speakers, 3,915 transcript segments, and 21,068 transcript
  words.

**Data safety:** Dashboard access uses read-only database queries. ASR,
diarization, speaker matching, and analytics generation are not
triggered by normal dashboard browsing.

## Project Progress

| Phase   | Scope                                    | Status    |
|---------|------------------------------------------|-----------|
| Phase 4 | Cross-file Speaker Matching              | Completed |
| Phase 5 | ASR and Speaker Alignment                | Completed |
| Phase 6 | Database and Data Modeling               | Completed |
| Phase 7 | Analytics and Visualization              | Completed |
| Phase 8 | Interactive Voice Intelligence Dashboard | Completed |

------------------------------------------------------------------------

<div align="center">

**AlgoNet · Voice Intelligence & Speaker Analytics**

*From audio recordings to structured, speaker-aware insights.*

</div>
