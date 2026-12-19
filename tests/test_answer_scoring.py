import unittest

from benchmark.metrics import accuracy, relaxed_exact_match


class AnswerScoringTests(unittest.TestCase):
    def test_alternative_spellings_are_independent(self):
        answers = ["Unit 4", "Fourth unit"]
        self.assertTrue(relaxed_exact_match("  FOURTH   unit\n", answers))
        self.assertTrue(relaxed_exact_match("Unit 4", answers))
        self.assertFalse(relaxed_exact_match("unit", answers))
        self.assertFalse(relaxed_exact_match(str(answers), answers))

    def test_substrings_and_embedded_numbers_are_not_answers(self):
        for prediction, answer in [
            ("no", "north"), ("north", "no"), ("row 3", "column 3"),
            ("5 and 7", "5"), ("12 kg", "12 m"), ("1,2", "12"),
            ("April 2020", "April 2021"), ("7", "7%"), ("10%", "0.1"),
        ]:
            with self.subTest(prediction=prediction, answer=answer):
                self.assertFalse(relaxed_exact_match(prediction, answer))

    def test_empty_values_never_match(self):
        for blank in ("", "   ", None, []):
            with self.subTest(blank=blank):
                self.assertFalse(relaxed_exact_match(blank, "north"))
                self.assertFalse(relaxed_exact_match("north", blank))
                self.assertFalse(relaxed_exact_match(blank, blank))

    def test_small_json_number_matches_its_decimal_rendering(self):
        self.assertTrue(relaxed_exact_match("0.00001", 1e-5))
        self.assertFalse(relaxed_exact_match("0.0001", 1e-5))
        self.assertFalse(relaxed_exact_match("nan", float("nan")))

    def test_default_requires_exact_years_and_counts_but_accepts_format_changes(self):
        self.assertFalse(relaxed_exact_match("2019", "2020"))
        self.assertFalse(relaxed_exact_match("101", "100"))
        self.assertTrue(relaxed_exact_match("1,000.0", 1000))
        self.assertTrue(relaxed_exact_match(".5 %", ["0.50%", "3%"]))
        self.assertTrue(relaxed_exact_match("0", 0))
        rows = [{"prediction": "2019", "answer": ["2020"]}]
        self.assertEqual(accuracy(rows)["correct"], 0)
        self.assertEqual(accuracy(rows, tolerance=0.05)["correct"], 1)

    def test_opt_in_tolerance_is_relative_to_the_reference(self):
        for prediction, answer in [
            ("1,050", 1000), ("-0.095", "-.1"), ("21 %", ["10%", "20%"]), ("0.0", 0),
        ]:
            with self.subTest(prediction=prediction, answer=answer):
                self.assertTrue(relaxed_exact_match(prediction, answer, tolerance=0.05))
        for prediction, answer in [("105.1", 100), ("0.11", ".1"), ("0.001", 0)]:
            with self.subTest(prediction=prediction, answer=answer):
                self.assertFalse(relaxed_exact_match(prediction, answer, tolerance=0.05))

    def test_only_labelled_rows_contribute_to_the_denominator(self):
        rows = [
            {"answer": ["a", "b"], "prediction": "b"},
            {"answer": "c", "prediction": ""},
            {"answer": "d"},
            {"prediction": "not labelled"},
        ]
        self.assertEqual(accuracy(rows), {"total": 3, "correct": 1, "accuracy": 1 / 3})
        self.assertIsNone(accuracy([])["accuracy"])
