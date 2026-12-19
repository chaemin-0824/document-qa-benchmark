from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rank_bm25 import BM25Okapi

from benchmark.parse_cache import ParsedDocument

_TOKEN_RE = re.compile(r"[\w가-힣]+", re.UNICODE)
_RUN_PREFIX = "parsed_text_bm25"


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Bm25Index:
    docs: list[ParsedDocument]
    tokenized: list[list[str]]
    bm25: BM25Okapi


@dataclass
class RetrievalHit:
    corpus_id: str
    score: float
    rank: int


def build_bm25_index(docs: list[ParsedDocument]) -> Bm25Index:
    indexed_docs = []
    tokenized = []
    for doc in docs:
        if doc.parse_status != "ok":
            continue
        # Index the source words without synthetic prompt headers such as [TEXT].
        tokens = tokenize(" ".join([doc.text, *doc.table_markup, *doc.table_descriptions]))
        indexed_docs.append(doc)
        tokenized.append(tokens)
    if not any(tokenized):
        raise ValueError("No searchable terms in the parsed corpus")

    from rank_bm25 import BM25Okapi

    return Bm25Index(docs=indexed_docs, tokenized=tokenized, bm25=BM25Okapi(tokenized))


def retrieve(index: Bm25Index, query: str, topk: int = 10) -> list[RetrievalHit]:
    if topk <= 0:
        raise ValueError("topk must be positive")
    q_tokens = tokenize(query)
    if not q_tokens:
        return []
    terms = set(q_tokens)
    scores = index.bm25.get_scores(q_tokens)
    ranked = []
    for doc, tokens, score in zip(index.docs, index.tokenized, scores, strict=True):
        overlap = len(terms.intersection(tokens))
        # A common term can have negative IDF. Use overlap to decide eligibility.
        if overlap:
            ranked.append((float(score), overlap, doc.corpus_id))
    ranked.sort(key=lambda hit: (-hit[0], -hit[1], hit[2]))
    return [
        RetrievalHit(corpus_id=docid, score=score, rank=rank)
        for rank, (score, _, docid) in enumerate(ranked[:topk], start=1)
    ]


def trec_run_name(dataset: str, source_id: str | None, revision: str | None) -> str:
    return f"{_RUN_PREFIX}:{dataset}:{source_id or 'default'}:{revision or 'unpinned'}"


def format_trec_rows(qid: str, hits: list[RetrievalHit], run_name: str = _RUN_PREFIX) -> list[str]:
    return [f"{qid} Q0 {hit.corpus_id} {hit.rank} {hit.score:.8f} {run_name}" for hit in hits]


def load_trec(path: str | Path, *, expected_run: str | None = None) -> dict[str, list[tuple[str, float]]]:
    """Read six-column TREC results in explicit rank order, including tied scores."""
    ranked: dict[str, list[tuple[int, str, float]]] = {}
    run_name = None
    with open(path, encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                qid, _, docid, rank_text, score_text, tag = line.split()
                rank, score = int(rank_text), float(score_text)
            except ValueError:
                raise ValueError(f"Invalid TREC record at line {line_no}") from None
            if rank < 1 or not math.isfinite(score):
                raise ValueError(f"Invalid TREC rank or score at line {line_no}")
            if run_name is None:
                run_name = tag
                # External runs and legacy files have no verifiable dataset tag.
                if expected_run is not None and tag.startswith(_RUN_PREFIX + ":") and tag != expected_run:
                    raise ValueError("TREC dataset, source or revision mismatch")
            elif tag != run_name:
                raise ValueError(f"Mixed TREC run tags at line {line_no}")
            ranked.setdefault(qid, []).append((rank, docid, score))

    if not ranked:
        raise ValueError("Empty TREC run")
    run = {}
    for qid, hits in ranked.items():
        hits.sort()
        # Recall@k and MRR@k use list positions. Dropping a missing rank would promote later hits.
        if any(rank != position for position, (rank, _, _) in enumerate(hits, 1)):
            raise ValueError(f"TREC ranks must be consecutive from 1 for query {qid}")
        if len({docid for _, docid, _ in hits}) != len(hits):
            raise ValueError(f"Duplicate document in TREC results for query {qid}")
        run[qid] = [(docid, score) for _, docid, score in hits]
    return run
