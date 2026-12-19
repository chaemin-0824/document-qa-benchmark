"""Re-score the twelve archived generation files without invoking a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from benchmark.metrics import DEFAULT_TOLERANCE, references, relaxed_exact_match

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "v12_on_visrag" / "today"
SAMPLE_SIZES = {"ChartQA": 63, "InfoVQA": 100, "MP-DocVQA": 100, "SlideVQA": 100}
MODES = ("image_only", "parsed_text_only", "parsed_visual")


def _valid_example(row: dict, dataset: str, mode: str) -> bool:
    if not isinstance(row, dict) or row.get("dataset") != dataset or row.get("method") != mode:
        return False
    for key in ("qid", "query", "generator_backend", "generator_model"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            return False

    pages = row.get("docids")
    if not isinstance(pages, list) or len(pages) != 1:
        return False
    if not isinstance(pages[0], str) or not pages[0].strip():
        return False
    if "response_model" in row and not isinstance(row["response_model"], str):
        return False
    needs_text = mode != "image_only"
    image_count = 0 if mode == "parsed_text_only" else 1
    return (
        row.get("retrieval_source") == "oracle_qrels"
        and type(row.get("topk")) is int and row["topk"] == 1
        and type(row.get("n_images")) is int and row["n_images"] == image_count
        and row.get("ocr_context_available") is needs_text
        and row.get("parsed_docids") == (pages if needs_text else [])
        and bool(references(row.get("answer")))
        and isinstance(row.get("prediction"), str)
    )


def read_run(path: Path, dataset: str, mode: str) -> tuple[list[dict], int, dict | None]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: expected a run object")
    rows = payload.get("rows")
    summary = payload.get("summary")
    metadata = payload.get("metadata")
    if "metadata" in payload and not isinstance(metadata, dict):
        raise ValueError(f"{path.name}: invalid metadata")
    size = SAMPLE_SIZES[dataset]
    if (
        not isinstance(rows, list) or len(rows) != size
        or not isinstance(summary, dict) or summary.get("dry_run")
        or type(summary.get("total")) is not int or summary["total"] != size
        or type(summary.get("correct")) is not int or not 0 <= summary["correct"] <= size
    ):
        raise ValueError(f"{path.name}: expected a summary and {size} predictions")
    seen = set()
    for index, row in enumerate(rows, 1):
        if not _valid_example(row, dataset, mode):
            raise ValueError(f"{path.name}: invalid oracle example on row {index}")
        if row["qid"] in seen:
            raise ValueError(f"{path.name}: duplicate question ID")
        seen.add(row["qid"])
        if row.get("generator_revision") != (metadata or {}).get("model_revision"):
            raise ValueError(f"{path.name}: inconsistent model revision")
    return rows, summary["correct"], metadata


def rescore(folder: Path, tolerance: float = DEFAULT_TOLERANCE) -> None:
    comparisons = {}
    text_hits = {}
    parse_models = {}
    gained = lost = empty = 0
    generators = set()
    run_settings = None
    lines = []
    for mode in MODES:
        saved_rates, new_rates = [], []
        for dataset, size in SAMPLE_SIZES.items():
            path = folder / f"{dataset}_{mode}_top1_first100.json"
            rows, saved, metadata = read_run(path, dataset, mode)
            if metadata is not None:
                # Image-only generation has no parser to compare with the two text modes.
                metadata = metadata.copy()
                parse_model = metadata.pop("parse_model", None)
                if mode == "parsed_text_only":
                    parse_models[dataset] = parse_model
                elif mode == "parsed_visual" and parse_model != parse_models.get(dataset):
                    raise ValueError(f"{path.name}: parser differs between text inputs")
            generators.update(
                (r["generator_backend"], r["generator_model"], r.get("response_model")) for r in rows
            )
            if len(generators) != 1:
                raise ValueError(f"{path.name}: expected a single generator across all runs")
            # Dataset revisions can differ between datasets. Model settings cannot.
            settings = None if metadata is None else {
                field: metadata.get(field)
                for field in ("model_revision", "max_new_tokens", "QWEN_MIN_PIXELS", "QWEN_MAX_PIXELS")
            }
            if not comparisons:
                run_settings = settings
            elif settings != run_settings:
                raise ValueError(f"{path.name}: run settings differ across files")
            examples = {r["qid"]: (r["query"], r["answer"], r["docids"]) for r in rows}
            # The original twelve runs predate metadata. Never mix them with a new run.
            if dataset not in comparisons:
                comparisons[dataset] = examples, metadata
            else:
                original_examples, original_metadata = comparisons[dataset]
                if metadata != original_metadata:
                    raise ValueError(f"{path.name}: run settings differ across modes")
                if examples != original_examples:
                    raise ValueError(f"{path.name}: examples differ across modes")
            empty += sum(not row["prediction"].strip() for row in rows)
            hits = {
                r["qid"] for r in rows
                if relaxed_exact_match(r["prediction"], r["answer"], tolerance)
            }
            if mode == "parsed_text_only":
                text_hits[dataset] = hits
            elif mode == "parsed_visual":
                gained += len(hits - text_hits[dataset])
                lost += len(text_hits[dataset] - hits)
            lines.append(f"{mode:<18} {dataset:<12} {size:>6} {saved:>11} {len(hits):>10}")
            saved_rates.append(saved / size)
            new_rates.append(len(hits) / size)
        lines.append(f"{'Macro accuracy':<38} {mean(saved_rates):>11.2%} {mean(new_rates):>10.2%}")
    backend, model, served_model = next(iter(generators))
    print(f"One fixed reference page per question (oracle). Generator: {served_model or model} ({backend})")
    if run_settings is None:
        print("These files omit run metadata. Model and dataset revisions cannot be verified.")
    print(f"Saved hits use archived scoring. New hits use numeric tolerance {tolerance:.2%}.")
    print(f"{'Mode':<18} {'Dataset':<12} {'Count':>6} {'Saved hits':>11} {'New hits':>10}")
    print("\n".join(lines))
    print(f"Parsed text vs both inputs: {gained} gained, {lost} lost.")
    print(f"Empty predictions across all modes (counted as misses): {empty}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ARCHIVE, help="Directory containing the 12 JSON files")
    parser.add_argument(
        "--tolerance", type=float, default=DEFAULT_TOLERANCE,
        help="Relative tolerance for numeric answers (default 0)",
    )
    args = parser.parse_args()
    try:
        rescore(args.results, args.tolerance)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
