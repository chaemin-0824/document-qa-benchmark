import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import parse_visrag_with_upstage as parser


def response(status, payload=None):
    return SimpleNamespace(status_code=status, json=lambda: payload)


class ParseTests(unittest.TestCase):
    def setUp(self):
        self.cache = {}
        self.writes = []
        self.rows = [{"corpus-id": "1", "image": object()}]
        self.http = SimpleNamespace(
            post=Mock(), Timeout=TimeoutError, ConnectionError=ConnectionError,
            RequestException=OSError,
        )

    def run_cli(self, *options, splits=None):
        def load_split(path, name, **kwargs):
            return self.rows if name == "corpus" else splits[name]

        modules = {
            "requests": self.http,
            "datasets": SimpleNamespace(load_dataset=load_split),
        }
        out = io.StringIO()
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, {"UPSTAGE_API_KEY": "test-token"}),
            patch.object(sys, "argv", ["parse", "--dataset", "ChartQA", *options]),
            patch.object(parser, "image_to_png_bytes", return_value=b"image"),
            patch.object(parser, "load_parse_cache", return_value=self.cache),
            patch.object(parser, "append_parse_cache", side_effect=lambda _, doc: self.writes.append(doc)),
            patch.object(parser.time, "sleep"),
            redirect_stdout(out), redirect_stderr(out),
        ):
            code = parser.main()
        self.assertNotIn("test-token", out.getvalue())
        self.assertNotIn("private page", out.getvalue())
        return code, out.getvalue()

    def test_transient_failures_retry_without_persisting_the_raw_response(self):
        self.http.post.side_effect = [
            TimeoutError("test-token private page"), response(429),
            response(200, {"content": {"markdown": "42"}, "extra": "private page"}),
        ]
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.http.post.call_count, 3)
        doc, = self.writes
        self.assertEqual(doc.text, "42")
        self.assertNotIn("private page", repr(doc))

    def test_parse_uses_document_digitization_endpoint_and_records_model(self):
        self.http.post.return_value = response(
            200, {"model": "document-parse-example", "content": {"text": "42"}}
        )
        revision = "b" * 40
        self.assertEqual(self.run_cli("--dataset-revision", revision)[0], 0)
        args, kwargs = self.http.post.call_args
        self.assertEqual(args[0], "https://api.upstage.ai/v1/document-digitization")
        self.assertEqual(kwargs["data"]["model"], "document-parse")
        self.assertEqual(kwargs["files"]["document"][0], "page.png")
        self.assertFalse(kwargs["allow_redirects"])
        doc, = self.writes
        self.assertEqual(doc.parse_model, "document-parse-example")
        self.assertEqual(doc.dataset_revision, revision)

    def test_refuses_to_mix_dataset_revisions_before_billing(self):
        self.cache["ChartQA:1"] = parser.ParsedDocument("ChartQA", "1", text="old")
        code, _ = self.run_cli("--dataset-revision", "d" * 40)
        self.assertEqual(code, 2)
        self.http.post.assert_not_called()

    def test_different_corpora_with_the_same_page_id_need_separate_caches(self):
        self.http.post.return_value = response(200, {"content": {"text": "ok"}})
        self.assertEqual(self.run_cli("--dataset-path", "custom/input")[0], 0)
        self.assertNotIn("custom/input", repr(self.writes))
        self.assertEqual(self.run_cli("--dataset-path", "custom/input")[0], 0)
        self.assertEqual(self.run_cli("--dataset-path", "other/input")[0], 2)
        self.assertEqual(self.run_cli()[0], 2)
        self.assertEqual(self.http.post.call_count, 1)

    def test_redirect_never_resubmits_a_page(self):
        self.http.post.return_value = response(307)
        self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual(self.writes[0].error, "http_307")
        self.assertEqual(self.http.post.call_count, 1)

    def test_parser_change_stops_before_mixing_models_in_the_cache(self):
        self.rows.append({"corpus-id": "2", "image": object()})
        self.http.post.side_effect = [
            response(200, {"model": model, "content": {"text": "42"}})
            for model in ("version-1", "version-2")
        ]
        code, output = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("Parser model changed", output)
        self.assertEqual([doc.parse_model for doc in self.writes], ["version-1"])

    def test_reports_missing_reference_page_even_on_dry_run(self):
        queries = [{"query-id": "q"}]
        splits = {"queries": queries, "qrels": [{"query-id": "q", "corpus-id": "missing"}]}
        options = ("--qrels-for-first-queries", "1", "--dry-run")
        code, output = self.run_cli(*options, splits=splits)
        self.assertEqual(code, 1)
        self.assertIn("1 reference page(s) missing", output)
        splits["qrels"].append({"query-id": "q", "corpus-id": "1"})
        self.assertEqual(self.run_cli(*options, "--limit", "1", splits=splits)[0], 0)
        self.http.post.assert_not_called()

    def test_unlabelled_queries_are_detected_before_api_use(self):
        queries = [{"query-id": "q"}]
        with self.assertRaisesRegex(ValueError, "no positive pages"):
            parser.reference_pages(queries, [{"query-id": "q", "score": 0}], 1)

    def test_resume_retries_only_the_failed_page(self):
        self.rows.append({"corpus-id": "2", "image": object()})
        ok = response(200, {"content": {"text": "ok"}})
        self.http.post.side_effect = [response(400), ok, ok]
        code, output = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("processed=2 failed=1", output)
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(
            [(d.corpus_id, d.parse_status) for d in self.writes],
            [("1", "failed"), ("2", "ok"), ("1", "ok")],
        )

    def test_auth_failure_stops_the_batch(self):
        self.rows.append({"corpus-id": "2", "image": object()})
        self.http.post.return_value = response(401, {"error": "private page"})
        self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual(self.http.post.call_count, 1)
        self.assertEqual(self.writes[0].error, "http_401")

    def test_exhausted_retries_do_not_leak_exception_details(self):
        self.http.post.side_effect = ConnectionError("test-token private page")
        self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual(self.http.post.call_count, 3)
        self.assertEqual(self.writes[0].error, "connection_failed")

    def test_http_success_without_a_parse_is_not_cached_as_ok(self):
        self.http.post.return_value = response(200, {"error": "private page"})
        self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual(self.http.post.call_count, 1)
        self.assertEqual(self.writes[0].error, "invalid_response")

    def test_page_markdown_already_contains_the_table(self):
        table = "| total |\n| --- |\n| 42 |"
        page = "Results\n\n" + table
        payload = {
            "content": {"markdown": page, "html": "<p>Results</p>", "text": "Results"},
            "elements": [
                {"category": "paragraph", "content": {"text": "Results"}},
                {"category": "table", "content": {"markdown": table, "text": "total 42"}},
                {"category": "table", "content": {"html": "<table>extra</table>"}},
            ],
        }
        self.assertEqual(parser.extract_upstage_text_tables(payload), (page, ["<table>extra</table>"], []))

    def test_coincidental_number_in_body_does_not_replace_a_labelled_table(self):
        table = "| units |\n| --- |\n| 42 |"
        payload = {"content": {"text": "Appendix\n42"}, "elements": [
            {"category": "table", "text": "42", "markdown": table}
        ]}
        self.assertEqual(parser.extract_upstage_text_tables(payload), ("Appendix\n42", [table], []))

    def test_elements_supply_missing_page_content(self):
        payload = {"elements": [
            {"category": "paragraph", "content": {"markdown": " ", "text": "Results", "html": "other"}},
            {"category": "table", "markdown": "| 42 |", "text": "42"},
            {"category": "table", "text": "Notes"},
        ]}
        self.assertEqual(parser.extract_upstage_text_tables(payload), ("Results", ["| 42 |"], ["Notes"]))

    def test_blank_response_is_retried_on_the_next_run(self):
        self.http.post.side_effect = [
            response(200, {"content": {"markdown": "  "}, "elements": []}),
            response(200, {"content": {"text": "recovered"}}),
        ]
        self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual(self.writes[0].error, "empty_response")
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.writes[-1].text, "recovered")

    def test_dry_run_and_zero_limit_never_submit_images(self):
        for option in [("--dry-run",), ("--limit", "0")]:
            self.assertEqual(self.run_cli(*option)[0], 0)
        self.http.post.assert_not_called()
        self.assertEqual(self.writes, [])
