
# Audio Dataset Exploratory Data Analysis

## 1. Dataset Overview

- Total files: 21
- Successfully analyzed: 21
- Failed files: 0
- Formats: M4A, MP3, OGG

## 2. Audio Metadata

### Sample Rate Distribution

| Sample Rate | Files |
|---|---:|
| 48000 Hz | 14 |
| 44100 Hz | 5 |
| 22050 Hz | 1 |
| 16000 Hz | 1 |

### Channel Distribution

| Channels | Files |
|---|---:|
| Mono | 17 |
| Stereo | 4 |

## 3. Duration Analysis

- Average duration: 767.36 seconds
- Minimum duration: 56.832 seconds
- Maximum duration: 1955.399 seconds

## 4. Signal Quality

Signal quality was evaluated using:

- RMS energy
- Peak amplitude
- Clipping ratio
- Low-energy ratio

Some files exhibit significantly higher
low-energy ratios, especially files 16 and 17.

Peak levels above 0 dBFS were observed
in a few decoded audio files and require
further verification.

## 5. Visual Analysis

Waveforms and spectrograms were generated
for representative audio files.

The visual analysis shows variations in
signal amplitude and frequency distribution.

## 6. Data Quality Findings

- Different sample rates across files.
- Both mono and stereo recordings.
- Significant variation in recording duration.
- Some recordings contain considerable
  low-energy intervals.

## 7. Preprocessing Recommendations

- Standardize audio sample rates.
- Convert audio to mono where appropriate.
- Preserve original audio files.
- Evaluate normalization.
- Apply Voice Activity Detection.
- Evaluate noise reduction only when needed.

## 8. Conclusion

The dataset is successfully ingested and
analyzed. The next phase will focus on
audio standardization, preprocessing,
and voice activity detection.
