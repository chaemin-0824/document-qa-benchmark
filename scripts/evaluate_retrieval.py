from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.metrics import mrr_at_k, recall_at_k, write_json
from benchmark.parse_cache import dataset_source_id
from benchmark.text_retrieval import load_trec, trec_run_name


def load_hf_qrels(
    dataset: str,
    dataset_path: str | None = None,
    cache_dir: str | None = None,
    revision: str | None = None,
) -> dict[str, set[str]]:
    from datasets import load_dataset

    path = dataset_path or f"openbmb/VisRAG-Ret-Test-{dataset}"
    ds = load_dataset(path, name="qrels", split="train", cache_dir=cache_dir, revision=revision)
    qrels: dict[str, set[str]] = {}
    for row in ds:
        if float(row.get("score", 1)) > 0:
            qrels.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
    return qrels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a TREC run with VisRAG retrieval metrics.")
    parser.add_argument("--dataset", required=True, choices=["ArxivQA", "ChartQA", "MP-DocVQA", "InfoVQA", "PlotQA", "SlideVQA"])
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--dataset-revision", help="Dataset commit SHA used during retrieval")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--trec", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    if args.k <= 0:
        parser.error("--k must be positive")
    if args.dataset_revision is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", args.dataset_revision):
        parser.error("--dataset-revision must be a full commit SHA")
    source_id = dataset_source_id(args.dataset, args.dataset_path)
    expected_run = trec_run_name(args.dataset, source_id, args.dataset_revision)
    ranked = load_trec(args.trec, expected_run=expected_run)
    run = {qid: [docid for docid, _ in hits] for qid, hits in ranked.items()}
    qrels = load_hf_qrels(args.dataset, args.dataset_path, args.cache_dir, args.dataset_revision)
    if not qrels:
        parser.error("No positive relevance judgments for this dataset")
    matched_queries = len(qrels.keys() & run.keys())
    if not matched_queries:
        parser.error(f"No shared queries between {len(qrels)} judgments and {len(run)} rankings")
    result = {
        "dataset": args.dataset,
        "dataset_revision": args.dataset_revision,
        "source_id": source_id,
        "k": args.k,
        "num_queries": len(qrels),
        "queries_with_results": matched_queries,
        "queries_only_in_qrels": len(qrels) - matched_queries,
        "queries_only_in_run": len(run) - matched_queries,
        f"MRR@{args.k}": mrr_at_k(run, qrels, k=args.k),
        f"Recall@{args.k}": recall_at_k(run, qrels, k=args.k),
    }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
