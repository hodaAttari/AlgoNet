import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from voice_intelligence.nlp.persian_normalizer import (
    normalize_persian,
    normalize_for_search
)


def test_arabic_characters():
    assert normalize_persian("كتاب و يار") == "کتاب و یار"


def test_diacritics():
    assert normalize_persian("سَلام") == "سلام"


def test_half_space():
    assert normalize_persian("می‌خواهم") == "می‌خواهم"


def test_whitespace():
    assert normalize_persian("  سلام    خوبی  ") == "سلام خوبی"


def test_digits():
    assert normalize_persian("سال ۱۴۰۵") == "سال 1405"


def test_search_punctuation():
    assert normalize_for_search("سلام، خوبی؟") == "سلام خوبی"


def test_empty():
    assert normalize_persian("") == ""


def test_idempotence():
    text = "كتابِ من، سال ۱۴۰۵"
    normalized = normalize_persian(text)
    assert normalize_persian(normalized) == normalized
