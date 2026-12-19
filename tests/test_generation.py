"""Generation checks with in-memory pages and a stubbed model."""

import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, mock_open, patch

from benchmark import v12_on_visrag as generation
from benchmark.parse_cache import ParsedDocument, dataset_source_id
from benchmark.v12_on_visrag import load_split


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.splits = {
            "queries": [
                {"query-id": "q1", "query": "First?", "answer": ["a", "b"]},
                {"query-id": "q2", "query": "Second?", "answer": "c"},
            ],
            "qrels": [
                {"query-id": "q1", "corpus-id": "2", "score": 0},
                {"query-id": "q1", "corpus-id": "1", "score": 1},
                {"query-id": "q2", "corpus-id": "2", "score": 1},
            ],
            "corpus": [
                {"corpus-id": 1, "image": Mock()},
                {"corpus-id": 2, "image": Mock()},
            ],
        }
        self.cache = {
            f"ChartQA:{page}": ParsedDocument("ChartQA", page, text=f"page {page}")
            for page in ("1", "2")
        }
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.load = stack.enter_context(patch.object(
            generation, "load_split", side_effect=lambda path, name, cache, revision: self.splits[name]
        ))
        self.read_cache = stack.enter_context(patch.object(
            generation, "load_parse_cache", return_value=self.cache
        ))
        self.generate = stack.enter_context(patch.object(
            generation, "call_generator", return_value={"prediction": "private-answer"}
        ))
        self.save = stack.enter_context(patch.object(generation, "save_run"))
        self.exists = stack.enter_context(patch.object(Path, "exists", return_value=False))
        self.output = stack.enter_context(redirect_stdout(StringIO()))

    def run_mode(self, mode, *args):
        generation.main([
            "--dataset", "ChartQA", "--oracle", "--mode", mode, "--parse-cache", "pages.jsonl", *args
        ])
        return self.save.call_args.args[1]

    def test_custom_dataset_location_is_not_exported(self):
        result = self.run_mode("image_only", "--dataset-path", "/private/dataset")
        self.assertIsNone(result["metadata"]["dataset_path"])
        self.assertEqual(result["metadata"]["source_id"], dataset_source_id("ChartQA", "/private/dataset"))
        self.assertNotIn("/private/dataset", repr(result))
        self.assertEqual(self.load.call_args.args[0], "/private/dataset")

    def test_cache_and_requested_source_must_match_in_both_directions(self):
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            self.run_mode("parsed_visual", "--dataset-path", "other/source")
        for page in self.cache.values():
            page.source_id = dataset_source_id("ChartQA", "other/source")
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            self.run_mode("parsed_visual")
        self.generate.assert_not_called()
        result = self.run_mode("parsed_visual", "--dataset-path", "other/source")
        self.assertEqual(result["metadata"]["source_id"], self.cache["ChartQA:1"].source_id)

    def test_mixed_parsers_stop_before_generation(self):
        self.cache["ChartQA:1"].parse_model = "v1"
        self.cache["ChartQA:2"].parse_model = "v2"
        with self.assertRaisesRegex(ValueError, "Mixed parser"):
            self.run_mode("parsed_visual")
        self.generate.assert_not_called()
        self.cache["ChartQA:2"].parse_model = "v1"
        self.assertEqual(self.run_mode("parsed_visual")["metadata"]["parse_model"], "v1")

    def test_image_only_ranking_must_match_dataset_version(self):
        tag = generation.trec_run_name("ChartQA", None, "a" * 40)
        with patch("builtins.open", mock_open(read_data=f"q1 Q0 1 1 1 {tag}\n")):
            with self.assertRaises(ValueError):
                generation.main([
                    "--dataset", "ChartQA", "--dataset-revision", "b" * 40,
                    "--mode", "image_only", "--trec", "run.trec", "--limit", "1",
                ])
        self.load.assert_not_called()
        self.generate.assert_not_called()

    def test_remote_generation_records_the_served_model_and_requests_zero_temperature(self):
        provider = Mock()
        request = provider.OpenAI.return_value.chat.completions.create
        response = request.return_value
        response.model = "model-snapshot"
        response.system_fingerprint = "example"
        response.choices = [Mock()]
        response.choices[0].message.content = "42"
        with patch.dict("sys.modules", {"openai": provider}), patch.dict(
            "os.environ", {"OPENAI_API_KEY": "example"}
        ):
            row = generation.call_gpt4o("q", [], "text", "alias", "parsed_text_only", 20)
        self.assertEqual(request.call_args.kwargs["temperature"], 0)
        self.assertEqual(row["response_model"], "model-snapshot")
        self.assertEqual(row["system_fingerprint"], "example")
        self.assertEqual(row["prediction"], "42")

    def test_provider_errors_do_not_expose_the_response_body(self):
        provider = Mock(OpenAIError=RuntimeError)
        request = provider.OpenAI.return_value.chat.completions.create
        request.side_effect = RuntimeError("sensitive-response")
        with patch.dict("sys.modules", {"openai": provider}), patch.dict(
            "os.environ", {"OPENAI_API_KEY": "example"}
        ):
            with self.assertRaises(RuntimeError) as error:
                generation.call_gpt4o("q", [], "text", "model", "parsed_text_only", 20)
        self.assertEqual(str(error.exception), "Generation failed (RuntimeError)")
        self.assertTrue(error.exception.__suppress_context__)

    def test_combined_mode_reads_cache_once_and_does_not_log_answers(self):
        rows = self.run_mode("parsed_visual")["rows"]
        self.read_cache.assert_called_once_with("pages.jsonl")
        self.assertEqual([r["parsed_docids"] for r in rows], [["1"], ["2"]])
        self.assertEqual([r["n_images"] for r in rows], [1, 1])
        self.assertEqual(rows[0]["answer"], ["a", "b"])
        self.assertEqual(rows[0]["prediction"], "private-answer")
        self.assertNotIn("private-answer", self.output.getvalue())

    def test_image_only_ignores_a_supplied_cache(self):
        row = self.run_mode("image_only", "--limit", "1")["rows"][0]
        self.read_cache.assert_not_called()
        self.assertEqual(self.generate.call_args.kwargs["parsed_context"], "")
        self.assertFalse(row["ocr_context_available"])
        self.assertEqual(row["parsed_docids"], [])
        self.assertEqual(row["n_images"], 1)

    def test_text_only_preserves_retrieved_rank_and_skips_image_loading(self):
        trec = "q1 Q0 1 2 0.4 test\nq1 Q0 2 1 0.9 test\n"
        with patch("builtins.open", mock_open(read_data=trec)):
            generation.main([
                "--dataset", "ChartQA", "--mode", "parsed_text_only", "--limit", "1",
                "--topk", "2", "--trec", "run.trec", "--parse-cache", "pages.jsonl",
            ])
        self.assertEqual([call.args[1] for call in self.load.call_args_list], ["queries"])
        row = self.save.call_args.args[1]["rows"][0]
        self.assertEqual(row["scores"], [0.9, 0.4])
        self.assertEqual(row["docids"], ["2", "1"])
        self.assertEqual(row["n_images"], 0)
        context = self.generate.call_args.kwargs["parsed_context"]
        self.assertEqual(context, "[Document 2]\n[TEXT]\npage 2\n\n[Document 1]\n[TEXT]\npage 1")

    def test_missing_or_failed_parse_stops_before_first_generation(self):
        for doc in [ParsedDocument("ChartQA", "2"), ParsedDocument("ChartQA", "2", parse_status="failed"), None]:
            with self.subTest(doc=doc):
                if doc is None:
                    del self.cache["ChartQA:2"]
                else:
                    self.cache["ChartQA:2"] = doc
                with self.assertRaisesRegex(ValueError, "parsed page"):
                    self.run_mode("parsed_visual")
        self.generate.assert_not_called()
        self.save.assert_not_called()

    def test_missing_image_fails_even_in_dry_run(self):
        self.splits["corpus"].pop()
        with self.assertRaisesRegex(ValueError, "Missing image"):
            self.run_mode("image_only", "--dry-run")
        self.generate.assert_not_called()
        self.save.assert_not_called()

    def test_dry_run_has_no_score_and_a_separate_default_output(self):
        data = self.run_mode("parsed_visual", "--dry-run")
        self.assertEqual(data["summary"], {"dry_run": True, "total": 2})
        self.assertTrue(self.save.call_args.args[0].name.endswith(".dry_run.json"))
        self.generate.assert_not_called()

    def test_every_retrieved_page_needs_evidence(self):
        trec = "q1 Q0 1 1 0.9 test\nq1 Q0 absent 2 0.4 test\n"
        with patch("builtins.open", mock_open(read_data=trec)), self.assertRaisesRegex(ValueError, "absent"):
            generation.main([
                "--dataset", "ChartQA", "--mode", "parsed_text_only", "--limit", "1",
                "--topk", "2", "--trec", "run.trec", "--parse-cache", "pages.jsonl",
            ])
        self.generate.assert_not_called()
        self.save.assert_not_called()

    def test_oracle_requires_an_explicit_positive_reference(self):
        self.splits["qrels"].pop()
        with self.assertRaisesRegex(ValueError, "No pages selected"):
            self.run_mode("parsed_visual")
        self.generate.assert_not_called()

    def test_invalid_options_fail_before_dataset_access(self):
        for args in [
            [], ["--oracle", "--trec", "run.trec"], ["--oracle", "--topk", "0"],
            ["--oracle", "--generator-backend", "minicpmv26"], ["--oracle", "--trust-remote-code"],
            ["--oracle", "--generator-backend", "minicpmv26", "--trust-remote-code"],
            ["--oracle", "--generator-backend", "minicpmv26", "--trust-remote-code",
             "--model-revision", "main"],
            ["--oracle", "--model-revision", "main"],
            ["--oracle", "--dataset-revision", "abc"],
            ["--oracle", "--generator-backend", "gpt4o", "--model-revision", "a" * 40],
        ]:
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                generation.main(["--dataset", "ChartQA", "--mode", "image_only", *args])
        self.load.assert_not_called()

    def test_minicpm_requires_opt_in_even_for_library_users(self):
        with self.assertRaisesRegex(ValueError, "trust-remote-code"):
            generation.call_minicpmv26("q", [], "", "example", "image_only", 2)
        with self.assertRaisesRegex(ValueError, "model-revision"):
            generation.call_minicpmv26("q", [], "", "example", "image_only", 2, trust_remote_code=True)
        self.run_mode("image_only", "--generator-backend", "minicpmv26", "--trust-remote-code",
                      "--model-revision", "c" * 40)
        self.assertTrue(self.generate.call_args.kwargs["trust_remote_code"])
        self.assertEqual(self.generate.call_args.kwargs["model_revision"], "c" * 40)

    def test_minicpm_pins_tokenizer_and_model_and_separates_cached_revisions(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        transformers = Mock()
        modules = {"torch": torch, "transformers": transformers}
        with patch.dict("sys.modules", modules), patch.object(generation, "_MODEL_CACHE", {}):
            for revision in ("a" * 40, "b" * 40):
                generation.call_minicpmv26(
                    "q", [], "", "example", "image_only", 2,
                    trust_remote_code=True, model_revision=revision,
                )
                for loader in (transformers.AutoModel, transformers.AutoTokenizer):
                    options = loader.from_pretrained.call_args.kwargs
                    self.assertEqual(options["revision"], revision)
                    self.assertEqual(options["code_revision"], revision)

    def test_default_paths_distinguish_experiment_settings(self):
        common = ["--dataset", "ChartQA", "--mode", "image_only"]
        variants = [
            ["--oracle"], ["--trec", "run.trec"], ["--oracle", "--limit", "1"],
            ["--oracle", "--generator-backend", "qwen2vl7b"],
        ]
        outputs = {generation.parse_args(common + options).output for options in variants}
        self.assertEqual(len(outputs), len(variants))

    def test_existing_results_stop_before_loading_unless_overwrite_is_explicit(self):
        self.exists.return_value = True
        for options in [(), ("--output", "saved.json")]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.run_mode("parsed_visual", *options)
        self.load.assert_not_called()
        self.read_cache.assert_not_called()
        self.generate.assert_not_called()
        self.save.assert_not_called()
        self.run_mode("parsed_visual", "--output", "saved.json", "--overwrite")
        self.assertTrue(self.save.call_args.kwargs["overwrite"])

    def test_pinned_run_records_effective_options_and_reuses_them_for_every_split(self):
        for page in self.cache.values():
            page.dataset_revision = "d" * 40
        with patch.dict("os.environ", QWEN_MIN_PIXELS="4096", QWEN_MAX_PIXELS="32768"):
            data = self.run_mode(
                "parsed_visual", "--model-revision", "a" * 40,
                "--dataset-revision", "d" * 40, "--max-new-tokens", "32",
            )
        self.assertEqual([c.args[1] for c in self.load.call_args_list], ["qrels", "queries", "corpus"])
        self.assertEqual({c.args[3] for c in self.load.call_args_list}, {"d" * 40})
        metadata = data["metadata"]
        self.assertEqual(metadata["dataset_revision"], "d" * 40)
        self.assertEqual(metadata["model_revision"], "a" * 40)
        self.assertEqual(metadata["max_new_tokens"], 32)
        self.assertEqual(metadata["QWEN_MIN_PIXELS"], 4096)
        self.assertEqual(metadata["QWEN_MAX_PIXELS"], 32768)
        self.assertEqual(self.generate.call_args.kwargs["pixel_limits"], (4096, 32768))
        self.assertEqual(self.generate.call_args.kwargs["model_revision"], "a" * 40)

    def test_unpinned_run_does_not_claim_revisions(self):
        metadata = self.run_mode("parsed_visual")["metadata"]
        self.assertIsNone(metadata["dataset_revision"])
        self.assertIsNone(metadata["model_revision"])

    def test_rejects_mismatched_cache_including_unpinned_inputs(self):
        for cached, requested in [(None, "a" * 40), ("b" * 40, None), ("a" * 40, "b" * 40)]:
            self.cache["ChartQA:1"].dataset_revision = cached
            options = ["--dataset-revision", requested] if requested else []
            with self.assertRaisesRegex(ValueError, "revision mismatch"):
                self.run_mode("parsed_visual", *options)
        self.generate.assert_not_called()

    def test_dataset_revision_reaches_loader(self):
        datasets = Mock()
        with patch.dict("sys.modules", {"datasets": datasets}):
            load_split("example", "corpus", None, "d" * 40)
        self.assertEqual(datasets.load_dataset.call_args.kwargs["revision"], "d" * 40)

    def test_qwen_weights_and_processor_share_revision_and_cache_key(self):
        torch, transformers = Mock(), Mock()
        torch.cuda.is_available.return_value = False
        modules = {"torch": torch, "transformers": transformers, "qwen_vl_utils": Mock()}
        processor = transformers.AutoProcessor.from_pretrained.return_value
        # Stop after loading, before tokenization and inference.
        processor.apply_chat_template.side_effect = StopIteration
        with patch.dict("sys.modules", modules), patch.object(generation, "_MODEL_CACHE", {}):
            for revision in ("a" * 40, "a" * 40, "b" * 40):
                with self.assertRaises(StopIteration):
                    generation.call_qwen2vl(
                        "q", [], "", "example", "image_only", 32, True, model_revision=revision
                    )
            for loader in (transformers.AutoProcessor, transformers.Qwen2VLForConditionalGeneration):
                revisions = [c.kwargs["revision"] for c in loader.from_pretrained.call_args_list]
                self.assertEqual(revisions, ["a" * 40, "b" * 40])
