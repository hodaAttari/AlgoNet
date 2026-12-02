import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DB_PATH = Path(os.getenv(
    "ALGONET_DB_PATH",
    str(PROJECT_ROOT / "data/database/algonet_phase6.db")
))

AUDIO_DIR = PROJECT_ROOT / "Audio"
ANALYTICS_DIR = PROJECT_ROOT / "reports/analytics"
