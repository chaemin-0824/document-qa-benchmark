from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ParsedDocument:
    dataset: str
    corpus_id: str
    text: str = ""
    table_markup: list[str] = field(default_factory=list)
    table_descriptions: list[str] = field(default_factory=list)
    parse_status: str = "ok"
    error: str = ""
    parse_model: str | None = None
    dataset_revision: str | None = None
    source_id: str | None = None


def dataset_source_id(dataset: str, dataset_path: str | None) -> str | None:
    """Keep paths out of results. Legacy caches refer to the default corpus."""
    if not dataset_path or dataset_path == f"openbmb/VisRAG-Ret-Test-{dataset}":
        return None
    source = Path(dataset_path)
    identity = str(source.resolve()) if source.exists() else dataset_path
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def cache_key(dataset: str, corpus_id: str) -> str:
    return f"{dataset}:{corpus_id}"


def single_parse_model(documents: Iterable[ParsedDocument]) -> str | None:
    """Allow legacy pages without model information only as a separate set."""
    models = {doc.parse_model for doc in documents if doc.parse_status == "ok"}
    if len(models) > 1:
        raise ValueError("Mixed parser models. Use a separate cache for each model.")
    return next(iter(models), None)


def _from_dict(payload: dict[str, Any]) -> ParsedDocument:
    if not isinstance(payload, dict):
        raise ValueError("Expected an object")
    for name in ("dataset", "corpus_id"):
        if not isinstance(payload.get(name), str) or not payload[name].strip():
            raise ValueError(f"Missing {name}")
    if payload.get("parse_status") not in ("ok", "failed"):
        raise ValueError("Unknown parse status")
    for name in ("text", "error"):
        if not isinstance(payload.get(name, ""), str):
            raise ValueError(f"Invalid {name}")
    # Early JSONL files called this field tables_markdown even for HTML tables.
    if "tables_markdown" in payload:
        if "table_markup" in payload and payload["table_markup"] != payload["tables_markdown"]:
            raise ValueError("Conflicting table fields")
        payload = {**payload, "table_markup": payload["tables_markdown"]}
    for name in ("table_markup", "table_descriptions"):
        items = payload.get(name, [])
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ValueError(f"Invalid {name}")
    for name, size in (("dataset_revision", 40), ("source_id", 64)):
        value = payload.get(name)
        if value is not None and (
            not isinstance(value, str) or len(value) != size or not re.fullmatch(r"[a-fA-F0-9]+", value)
        ):
            raise ValueError(f"Invalid {name}")
    if payload.get("parse_model") is not None and not isinstance(payload["parse_model"], str):
        raise ValueError("Invalid parse_model")
    doc = ParsedDocument(
        dataset=payload["dataset"],
        corpus_id=payload["corpus_id"],
        text=payload.get("text", ""),
        table_markup=payload.get("table_markup", []),
        table_descriptions=payload.get("table_descriptions", []),
        parse_status=payload["parse_status"],
        error=payload.get("error", ""),
        parse_model=payload.get("parse_model"),
        dataset_revision=payload.get("dataset_revision"),
        source_id=payload.get("source_id"),
    )
    if doc.parse_status == "ok" and not evidence_text(doc):
        raise ValueError("Successful parse has no usable content")
    return doc


def load_parse_cache(path: str | Path) -> dict[str, ParsedDocument]:
    p = Path(path)
    if not p.exists():
        return {}
    loaded: dict[str, ParsedDocument] = {}
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                doc = _from_dict(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"Invalid cache entry on line {line_no}") from exc
            key = cache_key(doc.dataset, doc.corpus_id)
            # A failed forced refresh must not discard a usable earlier parse.
            if key not in loaded or doc.parse_status == "ok":
                loaded[key] = doc
    return loaded


def append_parse_cache(path: str | Path, doc: ParsedDocument) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")


def evidence_text(doc: ParsedDocument) -> str:
    if doc.parse_status != "ok":
        return ""
    sections: list[str] = []
    if doc.text.strip():
        sections.append("[TEXT]\n" + doc.text.strip())
    if doc.table_markup:
        tables = "\n\n".join(t.strip() for t in doc.table_markup if t.strip())
        if tables:
            sections.append("[TABLES]\n" + tables)
    if doc.table_descriptions:
        descriptions = "\n".join(d.strip() for d in doc.table_descriptions if d.strip())
        if descriptions:
            sections.append("[TABLE DESCRIPTIONS]\n" + descriptions)
    return "\n\n".join(sections)
