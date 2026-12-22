"""Regression checks for pre-capture choice and the paired estimands."""

import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json

from report_retake_paper import factorial, paired_report
from cpu_enrollment import freeze
from retake_paper_bank import PROBES, SPEAKERS, TARGETS
from run_retake_paper import CROSSED, DIAGNOSTIC, NATIVE, Qwen, decision, diagnostic_audio, run


def score(errors, cosine=0.6):
    return {"errors": errors, "words": 10, "deletions": errors,
            "tail_delete": False, "failed": False, "cosine": cosine,
            "similarities": dict.fromkeys("ab", cosine)}


class RetakePaperTests(unittest.TestCase):
    def setUp(self):
        clips = {"a": "An empty desk", "b": "Three long roads",
                 "c": "Five peaches", "d": "Small gray dog waited quietly by the bridge"}
        self.clips = {name: {"text": text, "seconds": 5} for name, text in clips.items()}
        self.probes = {pair: [score(0) for _ in PROBES] for pair in NATIVE + CROSSED}
        self.probes[("a", "a")] = [score(1), score(0)]

    def test_request_uses_incumbent_only_and_routes_have_equal_option_count(self):
        self.probes[("c", "c")] = [score(2), score(0)]
        self.probes[("a", "c")] = [score(0), score(0)]
        self.probes[("c", "a")] = [score(0), score(0)]
        for rows in self.probes.values():
            for row in rows:
                row.pop("cosine")  # Independent score anchor is absent during selection.
        choices = decision(self.clips, self.probes, True)["a"]
        self.assertEqual(choices["coverage_single"][0], "d")
        self.assertEqual(choices["guided_single"], ("c", ("a", "a")))
        self.assertEqual(choices["guided_split"], ("c", ("a", "c")))
        self.assertEqual(choices["guided_split_reverse"], ("c", ("c", "a")))

    def test_factorial_and_complete_paper_tables(self):
        native = {''.join(pair): [score(2) for _ in TARGETS] for pair in NATIVE}
        crossed = {''.join(pair): [score(0 if pair[0] in "ab" else 1) for _ in TARGETS]
                   for pair in CROSSED}
        scores = {**native, **crossed}
        diagnostic = {pair: [score(2), score(2)] for pair in DIAGNOSTIC}
        reports = [{"engine": "qwen", "speaker": speaker, "bank_sha256": "fixture",
                    "decision_protocol": "starter-only-probes-v1", "clips": self.clips,
                    "decisions": decision(self.clips, self.probes, True, diagnostic),
                    "diagnostic_probes": {"".join(pair): rows for pair, rows in diagnostic.items()},
                    "probes": {"".join(pair): rows for pair, rows in self.probes.items()},
                    "targets": scores} for speaker in SPEAKERS]
        estimates = factorial(reports[0])["wer"]
        reports[0]["decisions"]["a"]["diagnostic_selective"] = ("c", ("a", "c"), 4)
        self.assertAlmostEqual(estimates["codec_text"], -0.05)
        self.assertAlmostEqual(estimates["embedding"], 0.05)
        self.assertAlmostEqual(estimates["interaction"], 0.3)
        with TemporaryDirectory() as folder:
            output = Path(folder)
            paired_report(reports, output)
            self.assertIn("Forced conditioning intervention",
                          (output / "paper-results.md").read_text(encoding="utf-8"))
            self.assertIn("selective_minus_random_matched",
                          (output / "paper-results.md").read_text(encoding="utf-8"))
            self.assertTrue((output / "paired-states.csv").is_file())
            results = json.loads((output / "paper-results.json").read_text())
            random_budget = results["aggregate"]["diagnostic_random_matched"]["diagnostic_renders"]
            self.assertEqual(random_budget, results["aggregate"]["diagnostic_selective"]["diagnostic_renders"])
            for panel in results["speaker_results"].values():
                self.assertEqual(panel["diagnostic_random_matched"]["diagnostic_renders"], random_budget)
            scores.pop("ac")
            with self.assertRaisesRegex(ValueError, "complete the locked matrix"):
                paired_report(reports, output)

    def test_cpu_fold_excludes_evaluation_speaker(self):
        panels = {speaker: [{key: {**score(0), "similarities": dict.fromkeys("abcd", 0.6)}
                             for key in "abcd"} for _ in PROBES] for speaker in SPEAKERS}
        decisions = {speaker: decision(self.clips, self.probes, False) for speaker in SPEAKERS}
        before = freeze(panels, decisions)
        held = SPEAKERS[0]
        for row in panels[held]:
            row["a"]["errors"] = 3
        after = freeze(panels, decisions)
        self.assertNotIn(held, after[held]["train"])
        self.assertEqual(before[held]["weights"], after[held]["weights"])
        self.assertNotEqual(before[SPEAKERS[1]]["weights"], after[SPEAKERS[1]]["weights"])

    def test_qwen_swaps_only_embedding_and_preserves_diagonal_object(self):
        @dataclass
        class Prompt:
            ref_spk_embedding: str
            ref_code: str
            ref_text: str

        engine = Qwen.__new__(Qwen)
        engine.torch = Mock()
        engine.soundfile = Mock()
        engine.model = Mock()
        engine.model.generate_voice_clone.return_value = ([[]], 24000)
        engine.prompts = {"a": Prompt("embedding a", "codec a", "text a"),
                          "c": Prompt("embedding c", "codec c", "text c")}
        engine.model.generate_voice_clone.return_value = ([[], []], 24000)
        engine.render_batch([(("a", "c"), "New text", Path("mock.wav")),
                             (("c", "c"), "Other text", Path("other.wav"))])
        kwargs = engine.model.generate_voice_clone.call_args.kwargs
        hybrid, diagonal = kwargs["voice_clone_prompt"]
        self.assertEqual(hybrid, Prompt("embedding a", "codec c", "text c"))
        self.assertIs(diagonal, engine.prompts["c"])
        self.assertEqual(kwargs["text"], ["New text", "Other text"])
        self.assertFalse(kwargs["do_sample"])

    def test_batch_oom_retries_in_order_and_reduces_future_batch_size(self):
        class Oom(Exception):
            pass

        engine = Qwen.__new__(Qwen)
        engine.torch = Mock(OutOfMemoryError=Oom)
        engine.batch_size = 4
        seen = []

        def render(batch):
            if len(batch) > 2:
                raise Oom()
            seen.extend(batch)

        engine.render_batch = render
        engine.render_with_oom_retry(list(range(4)))
        self.assertEqual(seen, list(range(4)))
        self.assertEqual(engine.batch_size, 2)

    def test_filter_preserves_duration_and_removes_high_frequency(self):
        import numpy as np

        t = np.arange(1600) / 16000
        low = np.sin(2 * np.pi * 1000 * t)
        high = np.sin(2 * np.pi * 4500 * t)
        actual = diagnostic_audio(low + high)
        np.testing.assert_allclose(actual, low, atol=1e-5)

    def test_qwen_lane_batches_probes_and_targets_with_diagnostics(self):
        speaker = SPEAKERS[0]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bank = root / "bank.json"
            bank.write_text("{}", encoding="utf-8")
            clips = {name: {**clip, "path": root / f"{name}.wav"}
                     for name, clip in self.clips.items()}
            clips["anchor"] = {"path": root / "anchor.wav"}
            output = root / "output"
            engine = Mock(batch_size=8, identity={})
            batches = []

            def generate(jobs):
                batches.append(len(jobs))
                for _, _, wav in jobs:
                    wav.write_bytes(b"mock wave")

            def evaluate(wav, text, references):
                expected = {"a", "b"} if wav.name.startswith("probe") else {"anchor"}
                self.assertEqual(set(references), expected)
                if expected == {"anchor"}:
                    self.assertTrue((output / speaker / "decisions.json").is_file())
                return score(0)

            engine.render_with_oom_retry.side_effect = generate
            args = SimpleNamespace(engine="qwen", bank=bank, output=output, speakers=[speaker],
                                   reuse_wavs=None, model_dir=root, speaker_model=root / "evaluator",
                                   reference_diagnostics=True, max_minutes=1, batch_size=8)
            with (patch("run_retake_paper.load_bank", return_value={speaker: clips}),
                  patch("run_retake_paper.make_evaluator", return_value=(lambda _: object(), evaluate)),
                  patch("run_retake_paper.Qwen", return_value=engine)):
                run(args)
            self.assertEqual(batches, [8] * 8 + [4])
            report = json.loads((output / speaker / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["diagnostic_probes"]), 4)
            self.assertEqual(len(report["targets"]), 12)


if __name__ == "__main__":
    unittest.main()
