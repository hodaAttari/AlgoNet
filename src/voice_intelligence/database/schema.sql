
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS audio_files (
    id INTEGER PRIMARY KEY,
    source_file TEXT NOT NULL UNIQUE,
    standardized_file TEXT,
    duration_seconds REAL,
    language TEXT,
    language_probability REAL,
    asr_processing_seconds REAL,
    diarization_processing_seconds REAL,
    asr_segment_count INTEGER,
    asr_word_count INTEGER,
    speaker_count INTEGER
);

CREATE TABLE IF NOT EXISTS local_speakers (
    local_speaker_id TEXT PRIMARY KEY,
    audio_file_id INTEGER NOT NULL,
    speaker_label TEXT,

    FOREIGN KEY (audio_file_id)
        REFERENCES audio_files(id)
);

CREATE TABLE IF NOT EXISTS speakers (
    global_speaker_id TEXT PRIMARY KEY,
    declared_member_count INTEGER NOT NULL,
    min_internal_similarity REAL,
    mean_internal_similarity REAL
);

CREATE TABLE IF NOT EXISTS speaker_memberships (
    local_speaker_id TEXT PRIMARY KEY,
    audio_file_id INTEGER NOT NULL,
    global_speaker_id TEXT NOT NULL,
    embedding_count INTEGER NOT NULL,
    speech_seconds REAL NOT NULL,

    FOREIGN KEY (local_speaker_id)
        REFERENCES local_speakers(local_speaker_id),

    FOREIGN KEY (audio_file_id)
        REFERENCES audio_files(id),

    FOREIGN KEY (global_speaker_id)
        REFERENCES speakers(global_speaker_id)
);

CREATE TABLE IF NOT EXISTS speaker_review_decisions (
    id INTEGER PRIMARY KEY,
    original_global_speaker_id TEXT NOT NULL,
    separated_local_speaker_id TEXT NOT NULL,
    new_global_speaker_id TEXT NOT NULL,
    decision TEXT NOT NULL,

    FOREIGN KEY (original_global_speaker_id)
        REFERENCES speakers(global_speaker_id),

    FOREIGN KEY (separated_local_speaker_id)
        REFERENCES local_speakers(local_speaker_id),

    FOREIGN KEY (new_global_speaker_id)
        REFERENCES speakers(global_speaker_id)
);

CREATE TABLE IF NOT EXISTS diarization_turns (
    id INTEGER PRIMARY KEY,
    audio_file_id INTEGER NOT NULL,
    local_speaker_id TEXT NOT NULL,
    speaker_label TEXT,
    turn_type TEXT NOT NULL
        CHECK (turn_type IN ('regular', 'exclusive')),
    turn_index INTEGER NOT NULL,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    duration_seconds REAL NOT NULL,

    FOREIGN KEY (audio_file_id)
        REFERENCES audio_files(id),

    FOREIGN KEY (local_speaker_id)
        REFERENCES local_speakers(local_speaker_id),

    UNIQUE(audio_file_id, turn_type, turn_index)
);

CREATE TABLE IF NOT EXISTS transcript_segments (
    id INTEGER PRIMARY KEY,
    audio_file_id INTEGER NOT NULL,
    segment_index INTEGER NOT NULL,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    text TEXT NOT NULL,

    FOREIGN KEY (audio_file_id)
        REFERENCES audio_files(id),

    UNIQUE(audio_file_id, segment_index)
);

CREATE TABLE IF NOT EXISTS transcript_words (
    id INTEGER PRIMARY KEY,
    segment_id INTEGER NOT NULL,
    word_index INTEGER NOT NULL,
    word TEXT NOT NULL,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    probability REAL,
    local_speaker_id TEXT,
    global_speaker_id TEXT,
    alignment_status TEXT NOT NULL,
    alignment_score REAL,
    candidate_speakers_json TEXT NOT NULL DEFAULT '[]',

    FOREIGN KEY (segment_id)
        REFERENCES transcript_segments(id),

    FOREIGN KEY (local_speaker_id)
        REFERENCES local_speakers(local_speaker_id),

    FOREIGN KEY (global_speaker_id)
        REFERENCES speakers(global_speaker_id),

    UNIQUE(segment_id, word_index),

    CHECK (
        alignment_status IN (
            'assigned',
            'assigned_point',
            'ambiguous',
            'no_overlap',
            'invalid_timestamp',
            'unmapped'
        )
    )
);

CREATE TABLE IF NOT EXISTS processing_runs (
    id INTEGER PRIMARY KEY,
    stage TEXT NOT NULL UNIQUE,
    model TEXT,
    method TEXT,
    configuration_json TEXT,
    total_files INTEGER,
    successful INTEGER,
    failed INTEGER
);

CREATE INDEX IF NOT EXISTS idx_turns_file
ON diarization_turns(audio_file_id);

CREATE INDEX IF NOT EXISTS idx_turns_speaker
ON diarization_turns(local_speaker_id);

CREATE INDEX IF NOT EXISTS idx_words_segment
ON transcript_words(segment_id);

CREATE INDEX IF NOT EXISTS idx_words_global_speaker
ON transcript_words(global_speaker_id);

CREATE INDEX IF NOT EXISTS idx_words_status
ON transcript_words(alignment_status);

CREATE INDEX IF NOT EXISTS idx_segments_file
ON transcript_segments(audio_file_id);

CREATE VIEW IF NOT EXISTS v_file_alignment_summary AS
SELECT
    af.source_file,
    COUNT(tw.id) AS total_words,
    SUM(
        CASE WHEN tw.alignment_status IN
            ('assigned', 'assigned_point')
        THEN 1 ELSE 0 END
    ) AS assigned_words,
    ROUND(
        100.0 * SUM(
            CASE WHEN tw.alignment_status IN
                ('assigned', 'assigned_point')
            THEN 1 ELSE 0 END
        ) / NULLIF(COUNT(tw.id), 0),
        2
    ) AS assignment_rate
FROM audio_files af
LEFT JOIN transcript_segments ts
    ON ts.audio_file_id = af.id
LEFT JOIN transcript_words tw
    ON tw.segment_id = ts.id
GROUP BY af.id;

CREATE VIEW IF NOT EXISTS v_global_speaker_summary AS
WITH membership_stats AS (
    SELECT
        global_speaker_id,
        COUNT(*) AS local_speaker_count,
        SUM(speech_seconds) AS total_speech_seconds
    FROM speaker_memberships
    GROUP BY global_speaker_id
),
word_stats AS (
    SELECT
        global_speaker_id,
        COUNT(*) AS total_words
    FROM transcript_words
    WHERE global_speaker_id IS NOT NULL
    GROUP BY global_speaker_id
)
SELECT
    s.global_speaker_id,
    COALESCE(m.local_speaker_count, 0) AS local_speaker_count,
    COALESCE(m.total_speech_seconds, 0) AS total_speech_seconds,
    COALESCE(w.total_words, 0) AS total_words
FROM speakers s
LEFT JOIN membership_stats m
    ON m.global_speaker_id = s.global_speaker_id
LEFT JOIN word_stats w
    ON w.global_speaker_id = s.global_speaker_id;
