import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmark.rescore import ARCHIVE, MODES, rescore


def sample(dataset, mode):
    has_text = mode != "image_only"
    return {
        "qid": "q1", "query": "How many?", "dataset": dataset, "method": mode,
        "answer": 0, "prediction": "0.0", "docids": ["page"],
        "retrieval_source": "oracle_qrels", "topk": 1,
        "n_images": int(mode != "parsed_text_only"),
        "ocr_context_available": has_text, "parsed_docids": ["page"] if has_text else [],
        "generator_backend": "local", "generator_model": "test-model",
    }


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(dataset, mode) for mode in MODES for dataset in ("A", "B")]

    def run_archive(self, settings=None):
        data = []
        for index, row in enumerate(self.rows):
            run = {"rows": [row], "summary": {"total": 1, "correct": 0}}
            if settings and settings[index] is not None:
                run["metadata"] = settings[index]
            data.append(json.dumps(run))
        output = io.StringIO()
        with (
            patch("benchmark.rescore.SAMPLE_SIZES", {"A": 1, "B": 1}),
            patch.object(Path, "read_text", side_effect=data),
            redirect_stdout(output),
        ):
            rescore(Path("example"))
        return output.getvalue()

    def test_recomputes_hits_including_zero(self):
        output = self.run_archive()
        self.assertIn("tolerance 0.00%", output)
        self.assertEqual(output.count("100.00%"), len(MODES))

    def test_published_comparison_reproduces_from_the_archived_predictions(self):
        with redirect_stdout(io.StringIO()) as output:
            rescore(ARCHIVE)
        lines = output.getvalue().splitlines()
        macro = [line.split()[-1] for line in lines if line.startswith("Macro accuracy")]
        self.assertEqual(macro, ["12.47%", "42.47%", "45.01%"])
        self.assertIn("Parsed text vs both inputs: 16 gained, 7 lost.", lines)
        self.assertIn("Empty predictions across all modes (counted as misses): 0", lines)

    def test_rejects_model_alias_served_by_different_snapshots(self):
        for row in self.rows:
            row["response_model"] = "first"
        self.rows[-1]["response_model"] = "second"
        with self.assertRaisesRegex(ValueError, "single generator"):
            self.run_archive()

    def test_rejects_different_generators_even_across_datasets(self):
        for row in self.rows:
            if row["dataset"] == "B":
                row["generator_model"] = "other-model"
        with self.assertRaisesRegex(ValueError, "single generator"):
            self.run_archive()

    def test_rejects_different_pages_for_same_question(self):
        self.rows[0]["docids"] = ["different-page"]
        with self.assertRaisesRegex(ValueError, "examples differ"):
            self.run_archive()

    def test_rejects_blank_reference_lists(self):
        self.rows[0]["answer"] = [" ", ""]
        with self.assertRaisesRegex(ValueError, "invalid oracle"):
            self.run_archive()

    def test_paired_counts_keep_gains_and_losses_separate(self):
        self.rows[2]["prediction"] = ""
        self.rows[5]["prediction"] = "1"
        output = self.run_archive()
        self.assertIn("1 gained, 1 lost", output)
        self.assertIn("counted as misses): 1", output)

    def test_rejects_missing_extracted_text(self):
        self.rows[-1]["ocr_context_available"] = False
        with self.assertRaisesRegex(ValueError, "invalid oracle"):
            self.run_archive()

    def test_same_questions_require_the_same_generation_settings(self):
        settings = [{"max_new_tokens": 32}] * len(self.rows)
        self.assertIn("100.00%", self.run_archive(settings))
        for changed in (None, {"max_new_tokens": 20}, {"dataset_revision": "e" * 40}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "settings differ"):
                self.run_archive([*settings[:-1], changed])

    def test_rejects_row_revision_that_disagrees_with_run(self):
        self.rows[0]["generator_revision"] = "a" * 40
        with self.assertRaisesRegex(ValueError, "model revision"):
            self.run_archive([{"model_revision": "b" * 40}] * len(self.rows))

    def test_only_the_two_text_modes_must_share_a_parser(self):
        settings = [{"parse_model": None}] * 2 + [{"parse_model": "version-1"}] * 4
        self.assertIn("100.00%", self.run_archive(settings))
        settings[-1] = {"parse_model": "version-2"}
        with self.assertRaisesRegex(ValueError, "parser differs"):
            self.run_archive(settings)

    def test_incomplete_examples_report_the_file_instead_of_a_key_error(self):
        del self.rows[0]["qid"]
        with self.assertRaisesRegex(ValueError, "A_image_only.*invalid oracle"):
            self.run_archive()
