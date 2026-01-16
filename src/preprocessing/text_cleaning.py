import re
from typing import Set


def clean_text(text: str, stop_words: Set[str]) -> str:
    text = str(text).lower()
    text = re.sub(r"\W", " ", text)
    text = re.sub(r"\s+", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)
