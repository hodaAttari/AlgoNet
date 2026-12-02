# Phase 7 - Analytics and Visualization

## 1. Dataset Overview

- Audio Files: 21
- Global Speakers: 68
- Local Speakers: 76
- Speaker Memberships: 75
- Unmapped Local Speakers: 1
- Total Transcript Words: 21,068
- Attributed Words: 19,596
- Unassigned Words: 1,472
- Speaker Assignment Rate: 93.01%

## 2. Speaker Analytics

Speaker-level statistics were generated for all 68
global speakers.

The analytics include:
- Local speaker membership counts
- Number of associated audio files
- Embedding counts
- Speech duration
- Transcript word counts
- Average ASR confidence

## 3. Cross-file Speaker Analytics

- Global Speakers: 68
- Cross-file Speakers: 4
- Single-file Speakers: 64
- Shared Speaker File Pairs: 7
- Speaker File Presence Records: 75

Three speakers were identified across three files,
and one speaker across two files.

## 4. Temporal Analytics

- Exclusive Diarization Turns: 5,266
- Exclusive Speech Duration: 10,754.62 seconds
- Speaker Switches: 3,138
- Timeline Bin Size: 60 seconds
- Timeline Bins: 280

### Turn Duration Statistics

- Median: 1.063 seconds
- P90: 4.708 seconds
- P95: 6.649 seconds
- P99: 14.04 seconds
- Maximum: 125.803 seconds

There are 116 turns longer than 10 seconds,
13 turns longer than 30 seconds,
and 6 turns longer than 60 seconds.

The longest turns are concentrated in 18.mp3.
These cases require manual audio verification and
are not automatically classified as errors.

## 5. Visualization

Five visualizations were generated:

1. Speaker Alignment Rate per File
2. Top 15 Global Speakers by Word Count
3. Speech Activity Over Time
4. Speaker Transitions per File
5. Speaker Turn Duration Distribution

All figures are saved under:

reports/analytics/figures/

## 6. Validation

- Total files: 21
- Total transcript words: 21,068
- Attributed words: 19,596
- Assignment rate: 93.01%
- Transition count: 3,138
- Visualization files: 5

All reported totals are consistent with the
previous processing phases.

## 7. Conclusion

Phase 7 successfully implements speaker analytics,
cross-file analysis, temporal analytics, and
visualization.

Manual review of unusually long speaker turns
remains a recommended quality-control step.
