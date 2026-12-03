"""
Split subcube construction.

A *site* is one canonical token that can be split by undoing the final BPE merge
that created it. Sites act on distinct canonical tokens, so every subset of sites
can be split simultaneously and the result is always a valid segmentation of the
same byte string. That gives an exact combinatorial cube {0,1}^m with no missing
corners.

Corner x (an int bitmask, bit i = site i) -> token id sequence.
Corner 0 is always the canonical tokenization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterator

# ---------------------------------------------------------------------------
# merges
# ---------------------------------------------------------------------------


def load_merges(hf_tokenizer) -> dict[str, tuple[str, str]]:
    """Map merged-piece -> (left parent, right parent) from a HF fast BPE tokenizer.

    BPE creates each multi-character token exactly once, by merging a specific
    ordered pair. Inverting that map gives each token its canonical split.

    Handles both merges formats seen in tokenizer.json:
      - list[str]   e.g. "Ġ t"
      - list[list]  e.g. ["Ġ", "t"]
    """
    spec = json.loads(hf_tokenizer.backend_tokenizer.to_str())
    model = spec["model"]
    if model.get("type") not in (None, "BPE"):
        raise ValueError(f"expected a BPE model, got {model.get('type')!r}")

    parents: dict[str, tuple[str, str]] = {}
    for entry in model["merges"]:
        if isinstance(entry, str):
            left, right = entry.split(" ", 1)
        else:
            left, right = entry
        merged = left + right
        # BPE should create each piece once; first occurrence wins if not.
        parents.setdefault(merged, (left, right))
    return parents


def load_vocab(hf_tokenizer) -> dict[str, int]:
    spec = json.loads(hf_tokenizer.backend_tokenizer.to_str())
    return spec["model"]["vocab"]


# ---------------------------------------------------------------------------
# subcube
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Site:
    """One splittable canonical token."""

    pos: int  # index into the canonical token list
    token_id: int
    piece: str  # the token's string form in BPE's byte alphabet
    left_id: int
    right_id: int
    left_piece: str
    right_piece: str

    def __repr__(self) -> str:
        return f"Site(pos={self.pos}, {self.piece!r} -> {self.left_piece!r}+{self.right_piece!r})"


class SplitSubcube:
    """The 2^m corners of independent single-token splits of one string."""

    def __init__(self, text: str, hf_tokenizer, max_sites: int | None = None):
        self.text = text
        self.tok = hf_tokenizer
        self.vocab = load_vocab(hf_tokenizer)
        self.parents = load_merges(hf_tokenizer)
        self.id_to_piece = {i: p for p, i in self.vocab.items()}

        self.canonical_ids: list[int] = hf_tokenizer.encode(text, add_special_tokens=False)
        self.sites: list[Site] = self._find_sites()
        if max_sites is not None and len(self.sites) > max_sites:
            # Keep the first max_sites; deterministic, and documented.
            self.sites = self.sites[:max_sites]

    # -- construction --------------------------------------------------------

    def _find_sites(self) -> list[Site]:
        sites = []
        for pos, tid in enumerate(self.canonical_ids):
            piece = self.id_to_piece.get(tid)
            if piece is None or piece not in self.parents:
                continue  # single byte, or not merge-derived
            left, right = self.parents[piece]
            if left not in self.vocab or right not in self.vocab:
                continue  # parent pruned from vocab; skip rather than guess
            sites.append(
                Site(
                    pos=pos,
                    token_id=tid,
                    piece=piece,
                    left_id=self.vocab[left],
                    right_id=self.vocab[right],
                    left_piece=left,
                    right_piece=right,
                )
            )
        return sites

    # -- geometry ------------------------------------------------------------

    @property
    def m(self) -> int:
        return len(self.sites)

    @property
    def n_corners(self) -> int:
        return 1 << self.m

    def corner_ids(self, x: int) -> list[int]:
        """Token ids for corner x (bit i set => site i is split)."""
        split_at = {s.pos: s for i, s in enumerate(self.sites) if (x >> i) & 1}
        out: list[int] = []
        for pos, tid in enumerate(self.canonical_ids):
            s = split_at.get(pos)
            if s is None:
                out.append(tid)
            else:
                out.extend((s.left_id, s.right_id))
        return out

    def corners(self) -> Iterator[tuple[int, list[int]]]:
        for x in range(self.n_corners):
            yield x, self.corner_ids(x)

    def n_tokens(self, x: int) -> int:
        return len(self.canonical_ids) + bin(x).count("1")

    # -- invariants ----------------------------------------------------------

    def check(self, full: bool = True) -> dict:
        """Executable correctness invariants. Raises on failure.

        These gate everything downstream: if the subcube perturbs anything other
        than segmentation, every number computed on it is meaningless.
        """
        report = {"text": self.text, "m": self.m, "n_corners": self.n_corners}

        # 1. canonical corner is the tokenizer's own output
        assert self.corner_ids(0) == self.canonical_ids, "corner 0 != canonical tokenization"

        seen = set()
        n_checked = 0
        for x in range(self.n_corners if full else min(self.n_corners, 256)):
            ids = self.corner_ids(x)

            # 2. round-trip: perturbs ONLY segmentation, byte for byte
            decoded = self.tok.decode(ids)
            assert decoded == self.text, (
                f"corner {x}: decode mismatch\n  got  {decoded!r}\n  want {self.text!r}"
            )

            # 3. every piece is in vocab (ids exist by construction; assert anyway)
            for tid in ids:
                assert tid in self.id_to_piece, f"corner {x}: id {tid} not in vocab"

            # 4. injectivity
            key = tuple(ids)
            assert key not in seen, f"corner {x}: duplicate token sequence"
            seen.add(key)

            # 5. token count is canonical + popcount
            assert len(ids) == self.n_tokens(x), f"corner {x}: token count mismatch"
            n_checked += 1

        report["corners_checked"] = n_checked
        report["ok"] = True
        return report

    def __repr__(self) -> str:
        return f"SplitSubcube({self.text!r}, m={self.m}, corners={self.n_corners})"
