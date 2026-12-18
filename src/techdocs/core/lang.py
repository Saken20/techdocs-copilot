"""Rule-based kk/ru/en detection; Kazakh-specific letters decide kk."""

from __future__ import annotations

from techdocs.core.types import Language

_KK_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
_KK_WORDS = {"қалай", "қандай", "үшін", "және", "бұл", "нені", "ма", "ме", "қай", "неше"}


def detect_language(text: str, default: Language = Language.RU) -> Language:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return default
    if any(c in _KK_LETTERS for c in letters):
        return Language.KK
    words = {w.strip("?.,!:;«»").lower() for w in text.split()}
    if words & _KK_WORDS:
        return Language.KK
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ")
    return Language.RU if cyr / len(letters) >= 0.3 else Language.EN
