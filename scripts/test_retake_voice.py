"""Regression tests for paired output retries and model calibration."""
import unittest
import numpy as np

from benchmark_completion import choose, compare, missing_end
from benchmark_voice import dns_quality


class VoiceTests(unittest.TestCase):
    def test_retry(self):
        line = "We leave after noon."
        self.assertEqual(choose(line, "We leave", line), (1, True))
        self.assertEqual(choose(line, "We leave", "We leave after"), (0, True))
        self.assertEqual(choose(line, line, ""), (0, False))
        self.assertEqual(choose(line, "", line), (1, True))
        self.assertFalse(missing_end(line, "Leave noon!"))
        self.assertFalse(missing_end(line, "We leave after dark."))

    def test_decision_is_blind_to_scoring_recognizer(self):
        text = "Please leave now"
        a = dict(whisper="please", zipformer=text, quality={"UTMOS": 4})
        b = dict(whisper=text, zipformer="please leave", quality={"UTMOS": 2})
        rows = compare([(text, [a, b])])
        self.assertEqual(rows["keep"]["wer"], 0)
        self.assertEqual(rows["keep_retry"]["UTMOS"], 2)
        self.assertEqual(rows["keep_retry"]["wer"], 1/3)
        self.assertEqual(rows["guided_retry"]["retried"], 0)

    def test_dns(self):
        def predict(x):
            self.assertEqual(x.shape, (144160,))
            return np.array([[2., 3., 4.]])
        self.assertAlmostEqual(dns_quality(predict, np.ones(16000)), -.06766283*16 + 1.11546468*4 + .04602535)
        with self.assertRaises(ValueError):
            dns_quality(predict, np.array([]))
