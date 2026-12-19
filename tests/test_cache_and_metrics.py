import json
import tempfile
import unittest
from pathlib import Path

from benchmark.metrics import mrr_at_k, recall_at_k
from benchmark.parse_cache import ParsedDocument, append_parse_cache, evidence_text, load_parse_cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name) / "parse.jsonl"

    def test_invalid_records_are_not_silently_treated_as_success(self):
        valid = {"dataset": "A", "corpus_id": "1", "text": "42", "parse_status": "ok"}
        for record in [
            None, {}, {"text": "42"}, {**valid, "parse_status": None},
            {**valid, "text": " "}, {**valid, "corpus_id": ""},
            {**valid, "tables_markdown": "a table"},
            {**valid, "table_markup": ["A"], "tables_markdown": ["B"]},
            {**valid, "source_id": "not a source id"},
            {**valid, "dataset_revision": 123},
        ]:
            with self.subTest(record=record):
                self.cache.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "line 1"):
                    load_parse_cache(self.cache)

    def test_failed_refresh_keeps_the_last_successful_parse(self):
        for doc in (
            ParsedDocument("A", "1", text="old"),
            ParsedDocument("A", "1", text="new"),
            ParsedDocument("B", "1", table_markup=["| 42 |"]),
            ParsedDocument("A", "1", parse_status="failed"),
        ):
            append_parse_cache(self.cache, doc)
        cache = load_parse_cache(self.cache)
        self.assertEqual(cache["A:1"].text, "new")
        self.assertIn("| 42 |", evidence_text(cache["B:1"]))
        self.assertNotIn("raw_upstage", self.cache.read_text(encoding="utf-8"))

    def test_legacy_html_survives_a_cache_round_trip(self):
        row = {"dataset": "A", "corpus_id": "1", "parse_status": "ok",
               "tables_markdown": ["<table>42</table>"]}
        self.cache.write_text(json.dumps(row) + "\n", encoding="utf-8")
        doc = load_parse_cache(self.cache)["A:1"]
        self.assertEqual(doc.table_markup, row["tables_markdown"])
        append_parse_cache(self.cache, doc)
        self.assertEqual(load_parse_cache(self.cache)["A:1"], doc)


class RetrievalMetricTests(unittest.TestCase):
    def test_only_queries_with_relevant_pages_are_scored(self):
        qrels = {"one": {"a", "b"}, "unlabelled": set(), "missing": {"z"}}
        run = {"one": ["x", "b", "b", "a"]}
        self.assertEqual(recall_at_k(run, qrels, k=3), 0.25)
        self.assertEqual(mrr_at_k(run, qrels, k=3), 0.25)
        self.assertEqual(recall_at_k(run, qrels, k=4), 0.5)

    def test_cutoff_must_be_positive(self):
        for metric in (mrr_at_k, recall_at_k):
            with self.assertRaises(ValueError):
                metric({}, {}, k=0)
