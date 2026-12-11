"""Text normalisation, label humanisation and duplicate (leakage) auditing."""
from __future__ import annotations

import re
from collections import Counter

_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    """Normalisation used ONLY for duplicate detection (models see raw text)."""
    t = text.lower().strip()
    t = _punct.sub(" ", t)
    return _ws.sub(" ", t).strip()


def humanize_label(label: str) -> str:
    """'change_ai_name' -> 'change ai name'. The option text given to option-aware models."""
    return label.replace("_", " ").replace("-", " ").strip()


def duplicate_audit(train_texts, test_texts) -> dict:
    """Exact duplicates (after normalisation) inside test and between train and test."""
    tr = {normalize(t) for t in train_texts}
    te_norm = [normalize(t) for t in test_texts]
    cross = sum(1 for t in te_norm if t in tr)
    within = sum(c - 1 for c in Counter(te_norm).values() if c > 1)
    return {
        "n_train": len(train_texts),
        "n_test": len(test_texts),
        "test_items_duplicated_in_train": cross,
        "frac_test_duplicated_in_train": cross / max(1, len(test_texts)),
        "within_test_duplicates": within,
    }


def token_jaccard(a: str, b: str) -> float:
    sa, sb = set(normalize(a).split()), set(normalize(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
