# Character-level perturbation operators, frozen: typo_eval.py records this file's sha256 in its
# output manifest, so the stimuli of a run can be traced to the exact operators. Nothing below this
# header has changed since the paper's runs.
"""Character-level perturbations used for the typo-robustness experiments.

Every operator is a pure function ``(word, index) -> word'`` so that the
*position within the word* is an explicit experimental factor.  That matters
because both replicated papers claim word-level "recovery" mechanisms, and a
recovery mechanism keyed on word identity should be far more sensitive to
edits at some positions (notably the first character, which anchors the
subword prefix) than at others.

Operators are grouped by what they do to the byte stream, which is the axis
along which byte-level and BPE models are expected to differ:

  in-alphabet edits   swap / delete / insert / substitute / case_flip
                      -> stay inside ASCII, 1 byte per character
  segmentation edits  space_split / space_join
                      -> move word boundaries without changing letters
  encoding edits      homoglyph
                      -> replace a 1-byte ASCII char with a multi-byte UTF-8
                         confusable, so byte models see a length change that
                         BPE models see as an unknown-token change
"""
from __future__ import annotations

import random
import re
import string
from typing import Callable, Dict, List, Optional, Tuple

# QWERTY neighbours, used so that substitutions look like real typing errors
# rather than uniform random noise.
_KEYBOARD = {
    "q": "wa", "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg", "y": "tugh",
    "u": "yihj", "i": "uojk", "o": "ipkl", "p": "ol", "a": "qwsz", "s": "awedxz",
    "d": "serfcx", "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "j": "huikmn",
    "k": "jiolm", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njk",
}

# ASCII -> visually confusable non-ASCII codepoint (all multi-byte in UTF-8).
_HOMOGLYPH = {
    "a": "а",  # CYRILLIC SMALL LETTER A
    "c": "с",  # CYRILLIC SMALL LETTER ES
    "e": "е",  # CYRILLIC SMALL LETTER IE
    "o": "о",  # CYRILLIC SMALL LETTER O
    "p": "р",  # CYRILLIC SMALL LETTER ER
    "x": "х",  # CYRILLIC SMALL LETTER HA
    "y": "у",  # CYRILLIC SMALL LETTER U
    "i": "і",  # CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I
    "s": "ѕ",  # CYRILLIC SMALL LETTER DZE
    "A": "А", "C": "С", "E": "Е", "O": "О", "P": "Р",
    "X": "Х", "Y": "У", "I": "І", "S": "Ѕ",
}


def swap(word: str, i: int, rng: random.Random) -> Optional[str]:
    """Transpose characters i and i+1 (the commonest real typing error)."""
    if i + 1 >= len(word):
        return None
    if word[i] == word[i + 1]:
        return None
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def delete(word: str, i: int, rng: random.Random) -> Optional[str]:
    if len(word) <= 2:
        return None
    return word[:i] + word[i + 1:]


def insert(word: str, i: int, rng: random.Random) -> Optional[str]:
    c = rng.choice(string.ascii_lowercase)
    return word[:i] + c + word[i:]


def substitute(word: str, i: int, rng: random.Random) -> Optional[str]:
    ch = word[i]
    nb = _KEYBOARD.get(ch.lower())
    if not nb:
        return None
    r = rng.choice(nb)
    r = r.upper() if ch.isupper() else r
    return word[:i] + r + word[i + 1:]


def case_flip(word: str, i: int, rng: random.Random) -> Optional[str]:
    ch = word[i]
    if not ch.isalpha():
        return None
    r = ch.lower() if ch.isupper() else ch.upper()
    return word[:i] + r + word[i + 1:]


def space_split(word: str, i: int, rng: random.Random) -> Optional[str]:
    """Insert a space inside the word, moving a word boundary."""
    if i == 0 or i >= len(word):
        return None
    return word[:i] + " " + word[i:]


def homoglyph(word: str, i: int, rng: random.Random) -> Optional[str]:
    g = _HOMOGLYPH.get(word[i])
    if g is None:
        return None
    return word[:i] + g + word[i + 1:]


OPERATORS: Dict[str, Callable[[str, int, random.Random], Optional[str]]] = {
    "swap": swap,
    "delete": delete,
    "insert": insert,
    "substitute": substitute,
    "case_flip": case_flip,
    "space_split": space_split,
    "homoglyph": homoglyph,
}

IN_ALPHABET = ["swap", "delete", "insert", "substitute", "case_flip"]
SEGMENTATION = ["space_split"]
ENCODING = ["homoglyph"]

_WORD_RE = re.compile(r"[A-Za-z]{4,}")


def word_spans(text: str, min_len: int = 4) -> List[Tuple[int, int]]:
    """Spans of alphabetic words long enough to admit interior edits."""
    return [(m.start(), m.end()) for m in _WORD_RE.finditer(text)
            if m.end() - m.start() >= min_len]


def position_bucket(i: int, n: int) -> str:
    """Where in the word an edit falls: first / interior / last character."""
    if i == 0:
        return "first"
    if i >= n - 1:
        return "last"
    return "interior"


def apply_one(text: str, op: str, rng: random.Random,
              position: Optional[str] = None) -> Optional[dict]:
    """Apply ``op`` once to a randomly chosen word of ``text``.

    ``position`` restricts the edit to the first / interior / last character of
    the word.  Returns None when no valid site exists.
    """
    spans = word_spans(text)
    rng.shuffle(spans)
    fn = OPERATORS[op]
    for s, e in spans:
        word = text[s:e]
        idxs = list(range(len(word)))
        if position is not None:
            idxs = [i for i in idxs if position_bucket(i, len(word)) == position]
        rng.shuffle(idxs)
        for i in idxs:
            new = fn(word, i, rng)
            if new is None or new == word:
                continue
            return {
                "text": text[:s] + new + text[e:],
                "op": op,
                "word": word,
                "new_word": new,
                "char_index": i,
                "position": position_bucket(i, len(word)),
                "char_offset": s + i,
            }
    return None


def apply_n(text: str, op: str, n: int, rng: random.Random,
            position: Optional[str] = None) -> Optional[dict]:
    """Apply ``op`` ``n`` times to distinct words."""
    cur = text
    edits = []
    used = set()
    for _ in range(n):
        spans = [sp for sp in word_spans(cur) if sp not in used]
        if not spans:
            return None
        r = apply_one(cur, op, rng, position)
        if r is None:
            return None
        cur = r["text"]
        edits.append({k: v for k, v in r.items() if k != "text"})
    return {"text": cur, "op": op, "n_edits": len(edits), "edits": edits}


def apply_rate(text: str, op: str, char_rate: float, rng: random.Random,
               position: Optional[str] = None) -> Optional[dict]:
    """Perturb a fixed *fraction* of the eligible characters in ``text``.

    Dosing by rate rather than by a fixed edit count keeps the manipulation
    comparable across contexts of different length, and reaches the noise levels
    at which typo robustness is normally reported (2.5%-20% of characters).
    Edits go into disjoint words so they cannot compound inside one word.
    """
    spans = word_spans(text)
    if not spans:
        return None
    n_chars = sum(e - s for s, e in spans)
    n_edits = min(max(1, int(round(char_rate * n_chars))), len(spans))
    chosen = sorted(rng.sample(spans, n_edits))
    fn = OPERATORS[op]
    out, edits, prev = [], [], 0
    for s, e in chosen:
        word = text[s:e]
        idxs = list(range(len(word)))
        if position is not None:
            idxs = [i for i in idxs if position_bucket(i, len(word)) == position]
        rng.shuffle(idxs)
        new, ci = None, None
        for i in idxs:
            cand = fn(word, i, rng)
            if cand is not None and cand != word:
                new, ci = cand, i
                break
        out.append(text[prev:s])
        out.append(new if new is not None else word)
        prev = e
        if new is not None:
            edits.append({"word": word, "new_word": new, "char_index": ci,
                          "position": position_bucket(ci, len(word)),
                          "char_offset": s + ci})
    out.append(text[prev:])
    if not edits:
        return None
    return {"text": "".join(out), "op": op, "char_rate": char_rate,
            "n_edits": len(edits), "n_eligible_chars": n_chars, "edits": edits}


def apply_at_distance(text: str, op: str, rng: random.Random,
                      nearest: bool = True) -> Optional[dict]:
    """Single edit in the word closest to (or farthest from) the end of ``text``.

    The scored target follows immediately after ``text``, so ``nearest``
    controls whether the perturbation sits adjacent to the prediction site or
    far upstream of it -- the locality axis of typo robustness.
    """
    spans = word_spans(text)
    if not spans:
        return None
    fn = OPERATORS[op]
    for s, e in (spans[::-1] if nearest else spans):
        word = text[s:e]
        idxs = list(range(len(word)))
        rng.shuffle(idxs)
        for i in idxs:
            new = fn(word, i, rng)
            if new is None or new == word:
                continue
            return {"text": text[:s] + new + text[e:], "op": op, "n_edits": 1,
                    "distance_words_from_target": sum(1 for a, _ in spans if a >= e),
                    "edits": [{"word": word, "new_word": new, "char_index": i,
                               "position": position_bucket(i, len(word)),
                               "char_offset": s + i}]}
    return None
