"""Terminology for v17: "labeled (training) patients" -> "training patients", "label size" -> "training size".

Shared by build_v19.py (manuscript and supplement) and make_additional_files_v2.py (Additional files 2 and 3), so the
three documents use the same wording. Sentence-specific rewrites live in build_v19.py; the rules here are generic.
"""
import re

NOTE_OLD = "Labeled patients: labeled training patients per fold."
NOTE_NEW = "Training patients: patients used for downstream training in each fold, excluding validation patients."

RULES = [  # (regex, replacement), applied in order
    (re.escape(NOTE_OLD), NOTE_NEW),
    (r"\b(\d+) labeled (HMP2|MSK) patients", r"\1 \2 training patients"),
    (r"\blabeled training patients", "training patients"),
    (r"\bLabeled training patients", "Training patients"),
    (r"\blabeled patients", "training patients"),
    (r"\bLabeled patients", "Training patients"),
    (r"\b(\d+) labeled \|", r"\1 training |"),
    (r"\blabel-size\b", "training-size"),
    (r"\blabel sizes\b", "training sizes"),
    (r"\bLabel sizes\b", "Training sizes"),
    (r"\blabel size\b", "training size"),
]


def retarget(text):
    counts = []
    for pat, rep in RULES:
        text, n = re.subn(pat, rep, text)
        counts.append((pat, n))
    return text, counts


def leftovers(text):
    """Every remaining occurrence of 'label' (any case), with context."""
    return [text[max(0, m.start() - 50): m.end() + 30].replace("\n", " ") for m in re.finditer(r"(?i)label", text)]
