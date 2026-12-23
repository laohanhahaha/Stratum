"""Shared CJK/identifier tokenization and pure-Python weighted BM25 scoring."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

FTS_TOKEN_RE = re.compile(r"[0-9A-Za-z_\-\u4e00-\u9fff]+")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_IDENT_SPLIT_RE = re.compile(r"[_\-\s./:]+")
_FILLER_WORDS = frozenset(
    ["a", "an", "the", "and", "or", "to", "for", "in", "of", "on", "with", "this", "that", "my", "is", "are", "at", "from", "by", "please", "一下", "一个", "这个", "中的", "帮我"]
)


def normalize_for_fts(text: str) -> str:
    """
    Preserve ASCII technical identifiers verbatim (e.g. TIM2_CR1, 0x40000000) while expanding
    contiguous CJK runs into overlapping bigrams so SQLite FTS5 unicode61 recalls unspaced Chinese.
    """

    def _expand_cjk(match: re.Match[str]) -> str:
        run = match.group(0)
        if len(run) == 1:
            return f" {run} "
        bigrams = " ".join(run[i : i + 2] for i in range(len(run) - 1))
        return f" {bigrams} "

    return CJK_RUN_RE.sub(_expand_cjk, text)


def tokenize_search_text(text: str) -> list[str]:
    """Tokenize mixed English/identifier/CJK text for in-memory BM25 ranking."""
    lowered = text.casefold()
    tokens: list[str] = []
    for raw in FTS_TOKEN_RE.findall(normalize_for_fts(lowered)):
        tokens.append(raw)
        if "_" in raw or "-" in raw:
            for part in _IDENT_SPLIT_RE.split(raw):
                if part and part != raw:
                    tokens.append(part)
    # Include unigrams for short single-character CJK overlap when part of longer runs.
    for match in CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        if len(run) >= 2:
            tokens.extend(run)
    return tokens


@dataclass(frozen=True, slots=True)
class CapabilityMetadata:
    """Local search metadata for capabilities (kept out of model tool schemas)."""

    name: str
    description: str
    aliases: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()
    # Common verbs can help rank tools but may be insufficient to select this domain.
    weak_terms: frozenset[str] = frozenset()


_DEFAULT_FIELD_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("name", 3.0),
    ("aliases", 2.5),
    ("keywords", 2.0),
    ("description", 1.0),
    ("examples", 0.75),
)


class BM25CapabilityIndex:
    """Lightweight, session-local field-weighted Okapi BM25 index over capability metadata."""

    def __init__(
        self,
        items: Sequence[CapabilityMetadata],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        field_weights: Sequence[tuple[str, float]] = _DEFAULT_FIELD_WEIGHTS,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._by_name: dict[str, CapabilityMetadata] = {}
        self._doc_tfs: dict[str, dict[str, float]] = {}
        self._doc_lens: dict[str, float] = {}
        self._aliases_fold: dict[str, frozenset[str]] = {}
        self._explicit_chars: dict[str, frozenset[str]] = {}
        df: Counter[str] = Counter()

        for item in items:
            self._by_name[item.name] = item
            self._explicit_chars[item.name] = frozenset(
                k for k in item.keywords if len(k) == 1 and CJK_RUN_RE.fullmatch(k)
            )
            weighted_tf: dict[str, float] = {}
            doc_len = 0.0
            for field_name, weight in field_weights:
                if weight <= 0.0:
                    continue
                raw_val = getattr(item, field_name)
                text = raw_val if isinstance(raw_val, str) else " ".join(raw_val)
                if not text:
                    continue
                counts = Counter(tokenize_search_text(text))
                for tok, count in counts.items():
                    contrib = count * weight
                    weighted_tf[tok] = weighted_tf.get(tok, 0.0) + contrib
                    doc_len += contrib
            self._doc_tfs[item.name] = weighted_tf
            self._doc_lens[item.name] = doc_len
            self._aliases_fold[item.name] = frozenset(a.strip().casefold() for a in item.aliases if a.strip())
            for tok in weighted_tf:
                df[tok] += 1

        n_docs = len(self._by_name)
        self._avgdl = (sum(self._doc_lens.values()) / n_docs) if n_docs else 0.0
        self._idf: dict[str, float] = {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def __len__(self) -> int:
        return len(self._by_name)

    def search(
        self,
        query: str,
        *,
        predicate: Callable[[str], bool] | None = None,
        limit: int | None = None,
    ) -> list[tuple[float, str]]:
        """Rank matching capability names descending by weighted BM25 score."""
        cleaned = query.strip()
        if not cleaned or not self._by_name:
            return []
        if cleaned == "*":
            names = sorted(name for name in self._by_name if predicate is None or predicate(name))
            return [(0.0, name) for name in (names[:limit] if limit is not None else names)]

        query_fold = cleaned.casefold()
        query_tokens = [
            token for token in dict.fromkeys(tokenize_search_text(cleaned))
            if token not in _FILLER_WORDS
        ]
        # A Chinese unigram inside a phrase can rank candidates, but only an
        # explicitly declared one-character keyword can establish relevance.
        anchors = {
            t for t in query_tokens
            if len(t) > 1 or not CJK_RUN_RE.fullmatch(t) or t == query_fold
        }

        avgdl = self._avgdl or 1.0
        ranked: list[tuple[float, str]] = []
        for name, tf_map in self._doc_tfs.items():
            exact = query_fold == name.casefold()
            alias = query_fold in self._aliases_fold[name]
            weak = self._by_name[name].weak_terms
            explicit = self._explicit_chars[name]
            if not (exact or alias) and not any(
                t in tf_map and (t in anchors or t in explicit) and (t not in weak or t == query_fold)
                for t in query_tokens
            ):
                continue
            if predicate is not None and not predicate(name):
                continue
            doc_len = self._doc_lens[name]
            norm = self._k1 * (1.0 - self._b + self._b * (doc_len / avgdl))
            score = 0.0
            for tok in query_tokens:
                tf = tf_map.get(tok, 0.0)
                if tf <= 0.0:
                    continue
                idf = self._idf.get(tok, 0.0)
                score += idf * ((tf * (self._k1 + 1.0)) / (tf + norm))
            if exact:
                score += 100.0
            elif alias:
                score += 20.0
            if score > 0.0:
                ranked.append((score, name))

        ranked.sort(key=lambda pair: (-pair[0], pair[1]))
        return ranked[:limit] if limit is not None else ranked
