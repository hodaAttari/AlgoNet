# Known Limitations

## Human Evaluation

- The current pilot dataset contains 120 seconds of manually annotated audio and 61 speaker turns across two recordings.
- Evaluation results are diagnostic and are not representative of the entire corpus.
- Cross-file speaker identity ground truth has not yet been established.

## ASR

- ASR performance varies substantially across recordings.
- Pilot WER is 80.25% for the evaluated clip from 3.m4a and 15.91% for the evaluated clip from 6.m4a.
- File 16.m4a exhibits a substantial discrepancy between ASR coverage (5.5%) and diarization coverage (71.7%).
- The root cause of this discrepancy remains undetermined.

## Diarization and Alignment

- Overlapping speech and short-duration speakers require further investigation.
- 1,472 out of 21,068 transcript words have no assigned speaker.
- Speaker assignment coverage must not be interpreted as speaker assignment accuracy.

## Speaker Matching

- The baseline cosine similarity threshold remains 0.90.
- Threshold sensitivity and clustering stability have been analyzed without identity ground truth.
- Local speaker 13_SPEAKER_01 has no extracted embedding or global membership.
- Two previous uncertain split decisions require future human verification.

## Future Work

- Extend the human-annotated evaluation dataset.
- Implement dynamic embedding-space visualization.
- Implement audio-based human speaker review.
- Establish gold cross-file speaker pairs.
- Conduct supervised threshold optimization.
- Investigate low-coverage ASR recordings.
- Perform controlled preprocessing and model ablation studies.