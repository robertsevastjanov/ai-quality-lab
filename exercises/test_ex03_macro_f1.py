"""Exercise 3: macro-F1 = the plain average of per-label F1 (every label counts equally)."""
import unittest

from quality_lab import metrics

LABELS = ["fraud_unclear", "other", "paid_unclear"]


class MacroF1(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(metrics.macro_f1(LABELS, LABELS, LABELS), 1.0)

    def test_known_value(self):
        expected = ["paid_unclear", "paid_unclear", "fraud_unclear", "other"]
        predicted = ["paid_unclear", "other", "paid_unclear", "other"]
        # per-label F1: paid 0.5, fraud 0.0, other 0.667  →  mean 0.389
        self.assertAlmostEqual(metrics.macro_f1(expected, predicted, LABELS), 0.389, places=3)

    def test_unused_label_counts_as_zero(self):
        self.assertAlmostEqual(metrics.macro_f1(["other"], ["other"], LABELS), 0.333, places=3)
