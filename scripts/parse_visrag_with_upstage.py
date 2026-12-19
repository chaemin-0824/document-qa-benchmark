from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.parse_cache import (
    ParsedDocument, append_parse_cache, cache_key, dataset_source_id, load_parse_cache,
    single_parse_model,
)

API_URL = "https://api.upstage.ai/v1/document-digitization"
PARSE_MODEL = "document-parse"
MAX_ATTEMPTS = 3
RETRYABLE_STATUS = {408, 429, 499, 500, 502, 503, 504}
RETRY_WAIT_SEC = 10
RATE_LIMIT_WAIT_SEC = 30


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _formats(item: dict[str, Any]) -> dict[str, str]:
    content = item.get("content")
    result = {}
    for key in ("markdown", "text", "html"):
        for source in (content, item):
            value = source.get(key) if isinstance(source, dict) else None
            if isinstance(value, str) and value.strip():
                result[key] = value.strip()
                break
    return result


def extract_upstage_text_tables(payload: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """Prefer one page rendering. Fall back to elements when it is missing."""
    page = next(iter(_formats(payload).values()), "")
    paragraphs, tables = [], []
    elements = payload.get("elements")
    if not isinstance(elements, list):
        elements = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        formats = _formats(element)
        category = str(element.get("category", element.get("type", ""))).strip().lower()
        if category == "table" and formats:
            tables.append(formats)
        elif not page and formats:
            paragraphs.append(next(iter(formats.values())))

    text = page or "\n\n".join(paragraphs)
    normalized = " ".join(text.split())
    page_lines = set(text.splitlines())
    markup, descriptions = [], []
    for table in tables:
        # A full-page rendering often already includes the element's table.
        if any(" ".join(table[k].split()) in normalized for k in ("markdown", "html") if k in table):
            continue
        value = table.get("markdown") or table.get("html")
        if value:
            markup.append(value)
        elif table["text"] not in page_lines:
            descriptions.append(table["text"])
    return text, list(dict.fromkeys(markup)), list(dict.fromkeys(descriptions))


class ParseError(RuntimeError):
    """Only local reason codes and HTTP status codes belong in a cache entry."""

    def __init__(self, reason: str, status: int | None = None):
        super().__init__(reason)
        self.status = status


def call_upstage(api_key: str, image_bytes: bytes) -> dict[str, Any]:
    import requests

    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"document": ("page.png", image_bytes, "image/png")}
    data = {"model": PARSE_MODEL, "output_formats": "['html', 'markdown']"}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.post(
                API_URL, headers=headers, files=files, data=data, timeout=120, allow_redirects=False,
            )
        except (requests.Timeout, requests.ConnectionError):
            error = ParseError("connection_failed")
            wait = RETRY_WAIT_SEC
        except requests.RequestException:
            raise ParseError("request_failed") from None
        else:
            status = response.status_code
            if 200 <= status < 300:
                try:
                    payload = response.json()
                except ValueError:
                    raise ParseError("invalid_json") from None
                if not isinstance(payload, dict) or not (
                    isinstance(payload.get("content"), dict) or isinstance(payload.get("elements"), list)
                ):
                    raise ParseError("invalid_response")
                return payload
            error = ParseError(f"http_{status}", status)
            if status not in RETRYABLE_STATUS:
                raise error
            wait = RATE_LIMIT_WAIT_SEC
        if attempt == MAX_ATTEMPTS:
            raise error
        print(f"Upstage {error}, attempt {attempt}/{MAX_ATTEMPTS}, retrying in {wait}s", flush=True)
        time.sleep(wait)


def reference_pages(queries, qrels, count: int) -> set[str]:
    """Collect all positive pages and reject an unlabelled sample before parsing."""
    selected = {str(row["query-id"]) for row in islice(queries, count)}
    if not selected:
        raise ValueError("Empty question set")
    unanswered = selected.copy()
    pages = set()
    for row in qrels:
        qid = str(row["query-id"])
        if qid in selected and float(row.get("score", 1)) > 0:
            pages.add(str(row["corpus-id"]))
            unanswered.discard(qid)
    if unanswered:
        raise ValueError(f"{len(unanswered)} questions have no positive pages")
    return pages


def parse_dataset(args: argparse.Namespace) -> int:
    api_key = os.environ.get("UPSTAGE_API_KEY", "")
    if not args.dry_run and not api_key:
        print("UPSTAGE_API_KEY is required unless --dry-run is set", file=sys.stderr)
        return 1

    from datasets import load_dataset

    dataset_path = args.dataset_path or f"openbmb/VisRAG-Ret-Test-{args.dataset}"
    source_id = dataset_source_id(args.dataset, args.dataset_path)
    output = Path(args.output or ROOT / "data" / "parsed" / f"{args.dataset}_upstage.jsonl")
    existing = load_parse_cache(output)
    cached = [doc for doc in existing.values() if doc.dataset == args.dataset and doc.parse_status == "ok"]
    if any(doc.dataset_revision != args.dataset_revision or doc.source_id != source_id for doc in cached):
        print("Dataset source or revision changed. Use a separate cache file.", file=sys.stderr)
        return 2
    parse_model = single_parse_model(cached)
    has_cached_pages = bool(cached)

    def load_split(name: str):
        return load_dataset(
            dataset_path, name=name, split="train",
            cache_dir=args.cache_dir, revision=args.dataset_revision,
        )

    corpus = load_split("corpus")
    pending: set[str] | None = None
    if args.qrels_for_first_queries is not None:
        pending = reference_pages(
            load_split("queries"), load_split("qrels"), args.qrels_for_first_queries,
        )
        print(f"target_docids_from_qrels={len(pending)}", flush=True)
    processed = 0
    failed = 0

    for row in corpus:
        if args.limit is not None and processed >= args.limit:
            break
        corpus_id = str(row["corpus-id"])
        if pending is not None:
            if not pending:
                break
            if corpus_id not in pending:
                continue
            pending.remove(corpus_id)
        key = cache_key(args.dataset, corpus_id)
        if key in existing and existing[key].parse_status == "ok" and not args.force:
            continue
        print(f"{args.dataset} page {processed + 1}", flush=True)
        if args.dry_run:
            processed += 1
            continue
        stop = False
        try:
            image_bytes = image_to_png_bytes(row["image"])
            raw = call_upstage(api_key, image_bytes)
            text, tables, descriptions = extract_upstage_text_tables(raw)
            if not (text or tables or descriptions):
                raise ParseError("empty_response")
            doc = ParsedDocument(
                dataset=args.dataset,
                corpus_id=corpus_id,
                text=text,
                table_markup=tables,
                table_descriptions=descriptions,
                parse_status="ok",
                dataset_revision=args.dataset_revision,
                source_id=source_id,
                parse_model=raw.get("model") if isinstance(raw.get("model"), str) else PARSE_MODEL,
            )
        except (ParseError, OSError, ValueError, KeyError, TypeError) as exc:
            failed += 1
            stop = isinstance(exc, ParseError) and exc.status in {401, 403}
            doc = ParsedDocument(
                dataset=args.dataset,
                corpus_id=corpus_id,
                parse_status="failed",
                error=str(exc) if isinstance(exc, ParseError) else "invalid_document",
            )
        if doc.parse_status == "ok":
            if has_cached_pages and doc.parse_model != parse_model:
                print("Parser model changed. Use a separate cache file.", file=sys.stderr)
                return 2
            parse_model = doc.parse_model
            has_cached_pages = True
        append_parse_cache(output, doc)
        if key not in existing or doc.parse_status == "ok":
            existing[key] = doc
        processed += 1
        if stop or (args.limit is not None and processed >= args.limit):
            break
        if args.delay_sec:
            time.sleep(args.delay_sec)

    print(f"processed={processed} failed={failed}")
    if pending and not failed and (args.limit is None or processed < args.limit):
        print(f"{len(pending)} reference page(s) missing from corpus", file=sys.stderr)
        return 1
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse VisRAG HF corpus images with Upstage Document Parse and cache JSONL evidence.")
    parser.add_argument("--dataset", required=True, choices=["ArxivQA", "ChartQA", "MP-DocVQA", "InfoVQA", "PlotQA", "SlideVQA"])
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--dataset-revision", help="Dataset commit SHA")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--qrels-for-first-queries", type=int, default=None, help="Parse only gold corpus pages for the first N evaluation queries.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--delay-sec", type=float, default=0.0)
    args = parser.parse_args()
    if args.dataset_revision is not None and not re.fullmatch(r"[a-fA-F0-9]{40}", args.dataset_revision):
        parser.error("--dataset-revision must be a full commit SHA")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must not be negative")
    if args.qrels_for_first_queries is not None and args.qrels_for_first_queries < 1:
        parser.error("--qrels-for-first-queries must be positive")
    if not math.isfinite(args.delay_sec) or args.delay_sec < 0:
        parser.error("--delay-sec must be finite and nonnegative")
    try:
        return parse_dataset(args)
    except ValueError:
        parser.error("Invalid dataset or cache record")
    except ImportError:
        parser.error("Install the dataset, image and HTTP dependencies before parsing")
    except Exception as exc:
        # Dataset readers may include the source row or request headers in errors.
        print(f"Parsing stopped ({type(exc).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
