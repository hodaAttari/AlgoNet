
import re
import unicodedata


CHAR_MAP = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ـ": "",
    "٠": "0",
    "١": "1",
    "٢": "2",
    "٣": "3",
    "٤": "4",
    "٥": "5",
    "٦": "6",
    "٧": "7",
    "٨": "8",
    "٩": "9",
    "۰": "0",
    "۱": "1",
    "۲": "2",
    "۳": "3",
    "۴": "4",
    "۵": "5",
    "۶": "6",
    "۷": "7",
    "۸": "8",
    "۹": "9",
})


def normalize_persian(text: str) -> str:

    if text is None:
        return ""

    text = unicodedata.normalize("NFKC", text)

    text = text.translate(CHAR_MAP)

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        text
    )

    # Remove directional control characters
    text = re.sub(
        r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]",
        "",
        text
    )

    # Preserve meaningful half-spaces
    text = re.sub(
        r"[ \t]*\u200c[ \t]*",
        "\u200c",
        text
    )

    text = re.sub(
        r"\u200c+",
        "\u200c",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_for_search(text: str) -> str:

    text = normalize_persian(text)

    # Treat half-space as a word separator
    text = text.replace("\u200c", " ")

    text = "".join(
        " "
        if unicodedata.category(char).startswith("P")
        else char
        for char in text
    )

    text = text.lower()

    return re.sub(
        r"\s+", " ", text
    ).strip()
