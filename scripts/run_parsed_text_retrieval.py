from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.parse_cache import dataset_source_id, load_parse_cache, single_parse_model
from benchmark.text_retrieval import build_bm25_index, format_trec_rows, retrieve, trec_run_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BM25 retrieval over Upstage parsed VisRAG evidence and write TREC output.")
    parser.add_argument("--dataset", required=True, choices=["ArxivQA", "ChartQA", "MP-DocVQA", "InfoVQA", "PlotQA", "SlideVQA"])
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--dataset-revision", help="Dataset commit SHA used for parsing")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--parse-cache", required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing TREC run")
    args = parser.parse_args(argv)

    if args.topk < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--topk and --limit must be positive")
    if args.dataset_revision is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", args.dataset_revision):
        parser.error("--dataset-revision must be a full commit SHA")
    output = Path(args.output or ROOT / "results" / "parsed_text_retrieval" / args.dataset / "test.trec")
    if output.exists() and not args.overwrite:
        parser.error("Ranking file exists. Choose a new --output or pass --overwrite.")

    dataset_path = args.dataset_path or f"openbmb/VisRAG-Ret-Test-{args.dataset}"
    cache = load_parse_cache(args.parse_cache)
    entries = [doc for doc in cache.values() if doc.dataset == args.dataset]
    docs = [doc for doc in entries if doc.parse_status == "ok"]
    if any(doc.dataset_revision != args.dataset_revision for doc in docs):
        parser.error("Dataset revision does not match the parsed documents")
    source_id = dataset_source_id(args.dataset, args.dataset_path)
    if any(doc.source_id != source_id for doc in docs):
        parser.error("Dataset source does not match the parsed documents")
    from datasets import load_dataset

    # Select the ID column directly. Iterating over full rows would decode page images.
    corpus = load_dataset(
        dataset_path, name="corpus", split="train",
        cache_dir=args.cache_dir, revision=args.dataset_revision,
    )
    corpus_ids = {str(value) for value in corpus.select_columns("corpus-id")["corpus-id"]}
    if not corpus_ids:
        parser.error("Cannot search an empty corpus")
    parsed_ids = {doc.corpus_id for doc in docs}
    if parsed_ids != corpus_ids:
        failed_ids = {doc.corpus_id for doc in entries if doc.parse_status == "failed"}
        unavailable = corpus_ids - parsed_ids
        parser.error(
            f"Full-corpus retrieval requires {len(corpus_ids)} successfully parsed pages. "
            f"Missing: {len(unavailable - failed_ids)}, failed: {len(unavailable & failed_ids)}, "
            f"unexpected: {len(parsed_ids - corpus_ids)}."
        )

    single_parse_model(docs)
    index = build_bm25_index(docs)
    queries = load_dataset(
        dataset_path, name="queries", split="train",
        cache_dir=args.cache_dir, revision=args.dataset_revision,
    )

    run_name = trec_run_name(args.dataset, source_id, args.dataset_revision)
    rows: list[str] = []
    count = 0
    for example in queries:
        qid = str(example["query-id"])
        query = str(example["query"])
        hits = retrieve(index, query, topk=args.topk)
        rows.extend(format_trec_rows(qid, hits, run_name))
        count += 1
        if args.limit is not None and count >= args.limit:
            break

    if not rows:
        parser.error("No ranked documents to write")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
        stream.write("\n".join(rows) + "\n")
    print(f"pages={len(docs)} queries={count} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
