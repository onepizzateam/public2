import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from retake_policy import Probe, compare, export_recovery
from run_guided_retake import capture


class RetakePolicyTest(unittest.TestCase):
    def test_export_recovery_stays_scoped_to_a_clear_omission(self):
        first = {"words": 11, "deletions": 5, "errors": 6, "cosine": 0.48}
        recovered = {"words": 11, "deletions": 0, "errors": 0, "cosine": 0.50}
        self.assertTrue(export_recovery(first, recovered).replace)
        self.assertFalse(export_recovery(first, {**recovered, "cosine": 0.40}).replace)
        self.assertFalse(export_recovery({**first, "deletions": 1}, recovered).replace)
        self.assertFalse(export_recovery(first, {"failure": "timeout"}).replace)

    def test_missing_or_failed_evidence_keeps_the_take(self):
        first = [Probe(2, 0.5), Probe(2, 0.5)]
        self.assertFalse(compare(first, first[:1]).replace)
        self.assertFalse(compare(first, [Probe(0, 0.8), Probe(0, None)]).replace)
        self.assertFalse(compare(first, [Probe(0, 0.8), Probe(0, 0.8, True)]).replace)

    def test_gain_in_one_metric_does_not_override_a_regression(self):
        first = [Probe(2, 0.5)] * 2
        self.assertEqual(compare(first, [Probe(0, 0.4)] * 2).reason, "quality_tradeoff")
        self.assertFalse(compare(first, [Probe(0, 0.8), Probe(3, 0.8)]).replace)

    def test_accepts_clarity_or_consistent_resemblance_gain(self):
        first = [Probe(2, 0.5)] * 2
        self.assertTrue(compare(first, [Probe(1, 0.5)] * 2).replace)
        self.assertTrue(compare(first, [Probe(2, 0.54)] * 2).replace)
        self.assertFalse(compare(first, first).replace)

    def test_capture_rejects_overlap_and_unconfirmed_use(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            spec = {
                "authorized_local_study": True,
                "development_probes": ["Probe one.", "Probe two."],
                "held_out_targets": ["Scoring line."],
            }
            for role in ("first", "retake", "anchor"):
                name = f"{role}.wav"
                (root / name).write_bytes(role.encode())
                spec[role] = {"wav": name, "text": f"Recording {role}."}
            manifest = root / "capture.json"
            manifest.write_text(json.dumps(spec), encoding="utf-8")
            self.assertEqual(len(capture(manifest)[0]), 3)
            spec["held_out_targets"] = ["PROBE ONE!"]
            manifest.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "distinct"):
                capture(manifest)
            spec["authorized_local_study"] = False
            manifest.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "permission"):
                capture(manifest)


if __name__ == "__main__":
    unittest.main()
