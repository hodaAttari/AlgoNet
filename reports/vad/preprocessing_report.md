
# Phase 2: Audio Preprocessing and Voice Activity Detection

## 1. Objective

The objective of this phase was to prepare the original audio
dataset for speaker diarization, speaker matching, and automatic
speech recognition (ASR).

The preprocessing pipeline focuses on audio standardization,
speech detection, speech segmentation, noise reduction, and
preserving timestamps relative to the original recordings.

## 2. Audio Standardization

The original dataset contains audio files with different formats,
sample rates, channel configurations, and recording durations.

FFmpeg was used to convert all recordings into a consistent
audio format.

| Parameter | Value |
|---|---|
| Output format | WAV |
| Sample rate | 16000 Hz |
| Channels | Mono |
| Encoding | PCM 16-bit |
| Total input files | 21 |
| Successful conversions | 21 |
| Failed conversions | 0 |

The original audio files were preserved without modification.

Standardized recordings are stored separately to ensure
reproducibility and prevent destructive preprocessing.

## 3. Voice Activity Detection

Silero VAD was selected as the primary speech detection model.

Unlike simple energy-based approaches, Silero VAD uses a
pretrained neural network to distinguish speech from
non-speech audio.

This approach was selected because the exploratory data
analysis revealed significant differences in recording
volume and low-energy ratios across the dataset.

### 3.1. Model Configuration

| Parameter | Value |
|---|---|
| Model | Silero VAD |
| Sample rate | 16000 Hz |
| Speech threshold | 0.5 |
| Minimum speech duration | 250 ms |
| Minimum silence duration | 300 ms |
| Speech padding | 150 ms |
| Timestamp resolution | 3 decimal places |

Speech padding was included to reduce the risk of cutting
the beginning or ending of spoken words.

Timestamp precision was increased to three decimal places
to reduce rounding errors during segment extraction.

### 3.2. VAD Results

| Metric | Result |
|---|---:|
| Total processed files | 21 |
| Successfully processed files | 21 |
| Failed files | 0 |
| Detected speech segments | 2942 |
| Total dataset duration | 16114.53 s |
| Total detected speech duration | 11316.56 s |
| Estimated non-speech duration | 4797.97 s |
| Average speech segment duration | 3.85 s |
| Estimated speech coverage | 70.22% |
| Estimated non-speech coverage | 29.78% |

Approximately 30% of the original recording duration was
excluded from the detected speech intervals.

This can reduce unnecessary processing in subsequent stages.

However, these percentages represent model predictions
rather than manually verified ground-truth measurements.

## 4. Speech Segmentation

All detected speech intervals were extracted as individual
WAV files using their corresponding timestamps.

| Metric | Result |
|---|---:|
| Expected segments | 2942 |
| Generated segments | 2942 |
| Failed files | 0 |
| Segment sample rate | 16000 Hz |
| Segment channels | Mono |
| Segment encoding | PCM 16-bit |

Each segment contains the following metadata:

- Unique segment identifier
- Original source file
- Standardized audio file
- Segment audio path
- Start timestamp
- End timestamp
- Segment duration
- Sample rate
- Channel count

All timestamps refer to the original recording timeline,
using the standardized recording as the extraction reference.

The original recordings were not shortened or overwritten.

This design allows speech segments to be linked to speaker
identities, transcripts, and dashboard timeline visualizations.

## 5. Quality Evaluation

### 5.1. Manual Listening

Selected speech segments from different recordings were
manually reviewed.

The evaluation focused on:

- Speech intelligibility
- Preservation of spoken words
- Segment boundary quality
- Remaining silence
- Background noise
- Audio distortion

Preliminary listening indicated that the extracted segments
were generally acceptable for subsequent processing.

A comprehensive manual annotation of all speech and
non-speech intervals was not performed.

### 5.2. Automated Validation

An automated validation script was implemented to verify
the technical consistency of the generated speech segments.

The validation checks include:

- Unique segment identifiers
- Audio file existence
- Correct sample rate
- Correct channel count
- Correct audio encoding
- Non-empty audio files
- Valid timestamp boundaries
- Duration consistency between audio and metadata

Validation results are stored in:
| Validation Metric | Result |
|---|---:|
| Total segments | 2942 |
| Valid segments | 2942 |
| Invalid segments | 0 |
| Validation status | Passed |

`reports/vad/validation_report.json`

The validation process checks data integrity rather than
the speech detection accuracy of the VAD model.

## 6. Noise Reduction Experiment

Noise reduction was evaluated as an experimental
preprocessing component.

Three approaches were considered:

| Method | Description |
|---|---|
| Original | Unmodified speech segment (baseline) |
| FFmpeg | FFT-based noise reduction |
| Noisereduce | Non-stationary spectral gating |

### 6.1. FFmpeg Configuration

The `afftdn` filter was used for frequency-domain
noise reduction.

| Parameter | Value |
|---|---|
| Filter | afftdn |
| Noise reduction | 10 dB |
| Noise floor | -40 dB |

### 6.2. Noisereduce Configuration

The Noisereduce library was used as an alternative
spectral gating approach.

| Parameter | Value |
|---|---|
| Stationary noise | False |
| Proportional noise reduction | 0.75 |

### 6.3. Experimental Samples

The following speech segments were selected for
preliminary comparison:

- `8_seg_0008.wav`
- `5_seg_0008.wav`
- `18_seg_0009.wav`

The evaluation criteria included perceived speech clarity,
background noise, naturalness, and potential distortion.

### 6.4. Observations

Preliminary manual listening indicated that denoised
versions provided better perceived audio quality than
the original samples.

However, no definitive ranking between the two noise
reduction methods has been established.

The impact of noise reduction on speaker diarization,
speaker embeddings, speaker matching, and ASR accuracy
has not yet been quantitatively evaluated.

### 6.5. Final Preprocessing Strategy

Both noise reduction methods were retained for further
experimentation.

Noise reduction was not applied globally to the dataset.

Original standardized recordings and extracted speech
segments were preserved to prevent the unnecessary loss
of speaker-specific acoustic information.

The following processing strategy was selected:

| Downstream Task | Initial Audio Input |
|---|---|
| Voice Activity Detection | Standardized audio |
| Speaker Diarization | Standardized full recordings |
| Speaker Embedding | Standardized audio |
| Speaker Matching | Standardized audio |
| Automatic Speech Recognition | Standardized or denoised audio, based on evaluation |

This strategy allows different preprocessing methods to
be evaluated independently for each downstream task.

## 7. Reproducibility and Data Management

The preprocessing pipeline was implemented using separate
Python modules.

| Module | Responsibility |
|---|---|
| standardization.py | Audio format conversion |
| vad.py | Speech interval detection |
| speech_segmenter.py | Speech segment extraction |
| noise_reduction.py | Noise reduction experiments |
| validate_segments.py | Segment integrity validation |

Generated audio files are stored separately from the
source code and excluded from Git version control.

Processing manifests and evaluation reports are retained
to support reproducibility, debugging, and integration
with subsequent pipeline stages.

### Generated Manifests

- `reports/standardization_manifest.json`
- `reports/vad/vad_manifest.json`
- `reports/vad/segments_manifest.json`
- `reports/vad/validation_report.json`

## 8. Limitations

The current preprocessing pipeline has several limitations:

- No manually annotated ground-truth speech intervals were
  available for quantitative VAD accuracy evaluation.

- Speech coverage is a model prediction and should not be
  interpreted as ground-truth speech duration.

- Manual listening was performed on a limited number
  of selected segments.

- Noise reduction was evaluated primarily through
  subjective listening.

- The impact of mono conversion on stereo recordings
  has not been independently evaluated.

- Timestamp consistency with the original compressed audio
  has not been independently verified.

- The effect of preprocessing on downstream model
  performance requires further investigation.

- Different recording conditions may require different
  VAD and noise reduction configurations.

## 9. Conclusion

The preprocessing pipeline successfully standardized
all 21 audio recordings and extracted 2942 timestamped
speech segments without reported processing failures.

The detected speech intervals account for approximately
70.22% of the total recording duration.

Audio standardization, voice activity detection, speech
segmentation, noise reduction experiments, and automated
validation were implemented as modular components.

The resulting dataset and metadata provide a structured
foundation for subsequent speaker diarization,
cross-file speaker matching, and speech recognition.

The next phase will focus on identifying individual
speakers and assigning speaker labels to speech intervals
while preserving their original recording timestamps.
