# Phase 6 — Database Validation Report

## Database
- Path: `/content/drive/MyDrive/AlgoNet/database/algonet_phase6_v2.db`

## Record Counts
- audio_files: 21
- local_speakers: 76
- speakers: 68
- speaker_memberships: 75
- diarization_turns: 11035
- transcript_segments: 3915
- transcript_words: 21068
- speaker_review_decisions: 2

## Speaker Validation
- Local speakers: 76
- Global speakers: 68
- Memberships: 75
- Unmapped speakers: ['13_SPEAKER_01']

## Alignment
- Transcript words: 21068
- Status distribution: `{'ambiguous': 323, 'assigned': 19479, 'assigned_point': 117, 'no_overlap': 1149}`
- Association errors: 0

## Diarization
- Turn distribution: `{'exclusive': 5266, 'regular': 5769}`

## Integrity
- Foreign key errors: 0
- Integrity check: ok

**Result: ALL VALIDATION CHECKS PASSED**