
import re
import unicodedata


def normalize_text(text):

    text = unicodedata.normalize(
        "NFKC", str(text)
    )

    translation = str.maketrans(
        "يك٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
        "یک01234567890123456789"
    )

    text = text.translate(translation)

    text = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        text
    )

    text = text.replace("\u200c", "")
    text = text.replace("\u0640", "")

    text = "".join(
        " " if unicodedata.category(c).startswith("P")
        else c
        for c in text
    )

    text = text.lower()

    return re.sub(
        r"\s+", " ", text
    ).strip()
