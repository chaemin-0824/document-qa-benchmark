"""The generated answer and the retrieval metrics must use the same ranking."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, Mock, mock_open, patch

from benchmark.parse_cache import ParsedDocument, dataset_source_id
from benchmark.text_retrieval import (
    RetrievalHit, build_bm25_index, format_trec_rows, load_trec, retrieve, trec_run_name,
)
from scripts import evaluate_retrieval, run_parsed_text_retrieval


class RankingTests(unittest.TestCase):
    def test_scores_then_unique_terms_then_ids_are_independent_of_cache_order(self):
        documents = [
            ("z", "red blue", 0.2), ("a", "blue red", 0.2), ("b", "red red", 0.2),
            ("other", "green", 0.0), ("rare", "red", -0.5), ("first", "red", 1.0),
        ]
        for ordered in (documents, documents[::-1]):
            bm25 = Mock()
            bm25.BM25Okapi.return_value.get_scores.return_value = [score for _, _, score in ordered]
            with patch.dict("sys.modules", {"rank_bm25": bm25}):
                index = build_bm25_index([ParsedDocument("ChartQA", key, text) for key, text, _ in ordered])
            hits = retrieve(index, "blue red")
            self.assertEqual([hit.corpus_id for hit in hits], ["first", "a", "z", "b", "rare"])
            self.assertEqual(hits[-1], RetrievalHit("rare", -0.5, 5))
            self.assertEqual(retrieve(index, "text"), [])

    def test_expected_run_checks_generated_tags_and_accepts_external_rankings(self):
        expected = trec_run_name("ChartQA", None, None)
        self.assertEqual(expected, "parsed_text_bm25:ChartQA:default:unpinned")
        for tag in (expected, "external", "parsed_text_bm25"):
            with patch("builtins.open", mock_open(read_data=f"q Q0 a 1 1 {tag}")):
                self.assertEqual(load_trec("run.trec", expected_run=expected), {"q": [("a", 1.0)]})
        for tag in (
            trec_run_name("SlideVQA", None, None),
            trec_run_name("ChartQA", "a" * 64, None),
            trec_run_name("ChartQA", None, "a" * 40),
        ):
            with patch("builtins.open", mock_open(read_data=f"q Q0 a 1 1 {tag}")):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    load_trec("run.trec", expected_run=expected)

    def test_mixed_tags_are_rejected_even_for_external_files(self):
        with patch("builtins.open", mock_open(read_data="q Q0 a 1 1 run1\np Q0 a 1 1 run2")):
            with self.assertRaisesRegex(ValueError, "Mixed TREC run tags"):
                load_trec("run.trec")

    def test_explicit_rank_wins_over_line_order_and_score_ties(self):
        hits = [RetrievalHit("z", 0.75, 1), RetrievalHit("a", 0.75, 2)]
        first, second = format_trec_rows("q", hits)
        text = f"{second}\n\nother Q0 z 1 -0.5 parsed_text_bm25\n{first}\n"
        with patch("builtins.open", mock_open(read_data=text)):
            run = load_trec("run.trec")
        self.assertEqual(run, {"q": [("z", 0.75), ("a", 0.75)], "other": [("z", -0.5)]})

    def test_malformed_lines_cannot_disappear_from_the_ranking(self):
        for row in (
            "truncated", "q Q0 b 2 0.2 run extra", "q Q0 b 0 0.2 run",
            "q Q0 b two 0.2 run", "q Q0 b 2 nan run", "q Q0 b 2 inf run",
        ):
            data = f"q Q0 a 1 1 run\n{row}"
            with self.subTest(row=row), patch("builtins.open", mock_open(read_data=data)):
                with self.assertRaisesRegex(ValueError, "line 2"):
                    load_trec("run.trec")

    def test_duplicate_or_missing_ranks_and_repeated_pages_are_ambiguous(self):
        for row in ("q Q0 b 1 0.2 run", "q Q0 b 3 0.2 run", "q Q0 a 2 0.2 run"):
            data = f"q Q0 a 1 1 run\n{row}"
            with self.subTest(row=row), patch("builtins.open", mock_open(read_data=data)):
                with self.assertRaises(ValueError):
                    load_trec("run.trec")


class RetrievalCommandsTests(unittest.TestCase):
    def test_existing_ranking_is_protected_before_dataset_access(self):
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(run_parsed_text_retrieval, "load_parse_cache") as load,
            redirect_stderr(StringIO()) as error,
            self.assertRaises(SystemExit),
        ):
            run_parsed_text_retrieval.main(["--dataset", "ChartQA", "--parse-cache", "pages"])
        self.assertIn("--overwrite", error.getvalue())
        load.assert_not_called()

    def test_wrong_run_stops_evaluation_before_loading_qrels(self):
        tag = trec_run_name("SlideVQA", None, None)
        with (
            patch("builtins.open", mock_open(read_data=f"q Q0 a 1 1 {tag}")),
            patch.object(evaluate_retrieval, "load_hf_qrels") as fetch,
            self.assertRaisesRegex(ValueError, "mismatch"),
        ):
            evaluate_retrieval.main(["--dataset", "ChartQA", "--trec", "run.trec"])
        fetch.assert_not_called()

    def test_malformed_run_is_rejected_before_fetching_judgments(self):
        with (
            patch("builtins.open", mock_open(read_data="bad")),
            patch.object(evaluate_retrieval, "load_hf_qrels") as fetch,
        ):
            with self.assertRaises(ValueError):
                evaluate_retrieval.main(["--dataset", "ChartQA", "--trec", "run.trec"])
        fetch.assert_not_called()

    def test_mismatched_cache_cannot_be_used_for_retrieval(self):
        document = ParsedDocument("ChartQA", "a", text="Red")
        for options in (["--dataset-path", "other/data"], ["--dataset-revision", "a" * 40]):
            with (
                self.subTest(options=options),
                patch.object(Path, "exists", return_value=False),
                patch.object(run_parsed_text_retrieval, "load_parse_cache", return_value={"a": document}),
                patch.object(run_parsed_text_retrieval, "build_bm25_index") as build,
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                run_parsed_text_retrieval.main(["--dataset", "ChartQA", "--parse-cache", "pages", *options])
            build.assert_not_called()

    def test_reference_only_failed_and_wrong_page_caches_stop_before_indexing(self):
        first = ParsedDocument("ChartQA", "a", text="Red")
        failed = ParsedDocument("ChartQA", "b", parse_status="failed")
        extra = ParsedDocument("ChartQA", "other", text="Blue")
        for entries, expected in [
            ([first], "Missing: 1, failed: 0, unexpected: 0"),
            ([first, failed], "Missing: 0, failed: 1, unexpected: 0"),
            ([first, extra], "Missing: 1, failed: 0, unexpected: 1"),
        ]:
            datasets = Mock()
            datasets.load_dataset.return_value.select_columns.return_value = {"corpus-id": ["a", "b"]}
            cache = {doc.corpus_id: doc for doc in entries}
            with (
                self.subTest(expected=expected),
                patch.object(Path, "exists", return_value=False),
                patch.dict("sys.modules", {"datasets": datasets}),
                patch.object(run_parsed_text_retrieval, "load_parse_cache", return_value=cache),
                patch.object(run_parsed_text_retrieval, "build_bm25_index") as build,
                redirect_stderr(StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                run_parsed_text_retrieval.main(["--dataset", "ChartQA", "--parse-cache", "private/cache"])
            self.assertIn(expected, error.getvalue())
            self.assertNotIn("private", error.getvalue())
            build.assert_not_called()

    def test_disjoint_query_sets_do_not_produce_a_zero_score(self):
        with (
            patch("builtins.open", mock_open(read_data="q1 Q0 page 1 1 run")),
            patch.object(evaluate_retrieval, "load_hf_qrels", return_value={"q2": {"page"}}),
            patch.object(evaluate_retrieval, "write_json") as write,
            redirect_stderr(StringIO()) as error,
            self.assertRaises(SystemExit),
        ):
            evaluate_retrieval.main(["--dataset", "ChartQA", "--trec", "private.trec", "--output", "scores"])
        self.assertIn("No shared queries", error.getvalue())
        self.assertNotIn("private", error.getvalue())
        write.assert_not_called()

    def test_complete_cache_must_use_one_parser_model(self):
        datasets = Mock()
        datasets.load_dataset.return_value.select_columns.return_value = {"corpus-id": ["a", "b"]}
        docs = {
            "a": ParsedDocument("ChartQA", "a", text="Red", parse_model="parser-1"),
            "b": ParsedDocument("ChartQA", "b", text="Blue", parse_model="parser-2"),
        }
        with (
            patch.dict("sys.modules", {"datasets": datasets}),
            patch.object(Path, "exists", return_value=False),
            patch.object(run_parsed_text_retrieval, "load_parse_cache", return_value=docs),
            patch.object(run_parsed_text_retrieval, "build_bm25_index") as build,
            self.assertRaisesRegex(ValueError, "Mixed parser models"),
        ):
            run_parsed_text_retrieval.main(["--dataset", "ChartQA", "--parse-cache", "pages"])
        build.assert_not_called()

    def test_limited_run_keeps_unanswered_queries_in_the_denominator(self):
        source = "example/charts"
        revision = "c" * 40
        options = ["--dataset", "ChartQA", "--dataset-path", source, "--dataset-revision", revision]
        source_id = dataset_source_id("ChartQA", source)
        docs = {
            page: ParsedDocument(
                "ChartQA", page, text=text, dataset_revision=revision, source_id=source_id,
                parse_model="document-parse",
            )
            for page, text in (("a", "Red"), ("b", "Red and blue"))
        }
        datasets = Mock()
        corpus = MagicMock()
        corpus.select_columns.return_value = {"corpus-id": ["a", "b"]}
        corpus.__iter__.side_effect = AssertionError("Page images should not be decoded")
        datasets.load_dataset.side_effect = [
            corpus,
            [{"query-id": "q", "query": "Red"}, {"query-id": "missing", "query": "Blue"}],
            [{"query-id": "q", "corpus-id": "b"}, {"query-id": "missing", "corpus-id": "a"}],
        ]
        bm25 = Mock()
        bm25.BM25Okapi.return_value.get_scores.return_value = [1.0, 0.5]
        with (
            patch.dict("sys.modules", {"datasets": datasets, "rank_bm25": bm25}),
            patch.object(run_parsed_text_retrieval, "load_parse_cache", return_value=docs),
            patch.object(Path, "mkdir"),
            patch.object(Path, "open", mock_open()) as opened,
            redirect_stdout(StringIO()) as logs,
        ):
            run_parsed_text_retrieval.main([
                *options, "--parse-cache", "pages", "--limit", "1", "--output", "private/results.trec",
                "--overwrite",
            ])
            opened.assert_called_once_with("w", encoding="utf-8")
            tag = trec_run_name("ChartQA", source_id, revision)
            ranking = opened().write.call_args.args[0]
            self.assertEqual([line.split()[5] for line in ranking.splitlines()], [tag, tag])
            ranking += f"other Q0 a 1 0.1 {tag}\n"
            with patch("builtins.open", mock_open(read_data=ranking)), redirect_stdout(StringIO()) as output:
                evaluate_retrieval.main([*options, "--trec", "private/results.trec", "--k", "2"])

        corpus.select_columns.assert_called_once_with("corpus-id")
        revisions = [call.kwargs["revision"] for call in datasets.load_dataset.call_args_list]
        self.assertEqual(revisions, [revision] * 3)
        self.assertNotIn("private", logs.getvalue() + output.getvalue())
        self.assertNotIn("results.trec", logs.getvalue() + output.getvalue())
        self.assertNotIn(source, logs.getvalue() + output.getvalue())
        result = json.loads(output.getvalue())
        self.assertEqual(result["source_id"], source_id)
        self.assertEqual(result["num_queries"], 2)
        self.assertEqual(result["queries_with_results"], 1)
        self.assertEqual(result["queries_only_in_qrels"], 1)
        self.assertEqual(result["queries_only_in_run"], 1)
        self.assertEqual(result["MRR@2"], 0.25)
        self.assertEqual(result["Recall@2"], 0.5)
