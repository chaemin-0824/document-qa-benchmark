from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from pathlib import Path
from typing import Iterable

DEFAULT_TOLERANCE = 0.0
# Accept grouped thousands, but never join separate numbers such as "1,2".
_INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = re.compile(rf"([+-]?(?:{_INTEGER}(?:\.[0-9]+)?|\.[0-9]+))\s*(%?)")


def _normalize(value: object) -> str:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return ""
    if isinstance(value, float):
        # JSON numbers can become 1e-05 even when the predicted text is 0.00001.
        return format(Decimal(str(value)), "f") if math.isfinite(value) else ""
    return " ".join(str(value).casefold().split())


def _matches(prediction: str, reference: str, tolerance: Decimal) -> bool:
    if prediction == reference:
        return True

    pred = _NUMBER.fullmatch(prediction)
    gold = _NUMBER.fullmatch(reference)
    if not pred or not gold or pred[2] != gold[2]:
        return False

    value = Decimal(pred[1].replace(",", ""))
    target = Decimal(gold[1].replace(",", ""))
    if tolerance == 0:
        return value == target
    return abs(value - target) <= tolerance * abs(target)


def references(answer: object) -> list[str]:
    values = answer if isinstance(answer, (list, tuple)) else [answer]
    return [s for value in values if (s := _normalize(value))]


def relaxed_exact_match(
    prediction: object, answer: object, tolerance: float = DEFAULT_TOLERANCE
) -> bool:
    """Compare whole answers. Numeric tolerance is opt-in because years and counts matter."""
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0, 1)")
    pred = _normalize(prediction)
    if not pred:
        return False
    margin = Decimal(str(tolerance))
    return any(_matches(pred, ref, margin) for ref in references(answer))


def accuracy(
    rows: Iterable[dict],
    pred_key: str = "prediction",
    answer_key: str = "answer",
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict:
    """Count labelled examples, including those without a prediction."""
    total = 0
    correct = 0
    for row in rows:
        if not references(row.get(answer_key)):
            continue
        total += 1
        correct += relaxed_exact_match(row.get(pred_key), row[answer_key], tolerance)
    return {"total": total, "correct": correct, "accuracy": (correct / total if total else None)}


def _judged_rankings(
    run: dict[str, list[str]], qrels: dict[str, set[str]], k: int,
) -> Iterable[tuple[list[str], set[str]]]:
    """Skip unlabelled queries. A labelled query missing from the run is a miss."""
    if k < 1:
        raise ValueError("k must be positive")
    for qid, relevant in qrels.items():
        if relevant:
            yield run.get(qid, [])[:k], relevant


def mrr_at_k(run: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 10) -> float:
    total = 0.0
    count = 0
    for ranking, relevant in _judged_rankings(run, qrels, k):
        count += 1
        for rank, docid in enumerate(ranking, start=1):
            if docid in relevant:
                total += 1.0 / rank
                break
    return total / count if count else 0.0


def recall_at_k(run: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 10) -> float:
    total = 0.0
    count = 0
    for ranking, relevant in _judged_rankings(run, qrels, k):
        count += 1
        total += len(relevant.intersection(ranking)) / len(relevant)
    return total / count if count else 0.0


def write_json(path: str | Path, payload: object) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
