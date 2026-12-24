"""Check the independent enrollment comparison and blind response mapping."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_replacement_asr import score

from listen_replacement import export, tally
from report_replacement import analyze
from retake_paper_bank import publish_json
from score_retake_pilot import sha256, words
from validate_replacement import DIAGNOSTICS, HOLDOUT, LINES


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        bank = self.root / "bank"
        bank.mkdir()
        speakers = {}
        for speaker in HOLDOUT:
            folder = self.root / "run" / speaker
            folder.mkdir(parents=True)
            anchor = bank / f"{speaker}.wav"
            anchor.write_bytes(speaker.encode())
            speakers[speaker] = {name: {"seconds": 5, "text": text} for name, text in
                                 zip("abcd", ["one", "two", "mountains", "ferry"])}
            speakers[speaker]["anchor"] = {"file": anchor.name, "sha256": sha256(anchor)}
            choices = {start: {"keep": start, "fixed": "c", "coverage": "c", "guided": "d"}
                       for start in "ab"}
            probes = {"a": [], "b": []}
            for name in probes:
                for i, line in enumerate(DIAGNOSTICS):
                    probe = folder / f"probe-{name}-{i}.wav"
                    probe.write_bytes(line.encode())
                    probes[name].append({"timing": "elapsed_ms=200", "failed": False,
                                         "sha256": sha256(probe), "words": len(line.split()),
                                         "errors": int(i == 0)})
            publish_json(folder / "choices.json", {"choices": choices, "probes": probes})
            outcomes = {}
            for reference in "abcd":
                outcomes[reference] = []
                for i, line in enumerate(LINES):
                    audio = folder / f"target-{reference}-{i}.wav"
                    audio.write_bytes(audio.name.encode())
                    outcomes[reference].append({
                        "failed": False, "words": len(words(line).split()), "cosine": 0.5,
                        "transcript": line,
                        "errors": int(reference != "d"), "deletions": 0, "tail_delete": False,
                        "sha256": sha256(audio), "timing": "elapsed_ms=850 audio_frames=48000 sample_rate=48000",
                    })
            publish_json(folder / "outcomes.json", outcomes)
        publish_json(bank / "bank.json", {"speakers": speakers})
        publish_json(self.root / "run/protocol.json",
                     {"bank_sha256": sha256(bank / "bank.json"), "speakers": HOLDOUT,
                      "targets": LINES, "probes": DIAGNOSTICS})

    def test_random_expectation_and_incomplete_matrix(self):
        result = analyze(self.root)
        aggregate = result["aggregate"]
        self.assertEqual(aggregate["uniform"]["wer"], aggregate["fixed"]["wer"] / 2)
        self.assertEqual(result["guidance_changed_request"], 8)
        self.assertEqual(aggregate["keep"]["extra_s"], 0)
        self.assertAlmostEqual(result["renderer_timing"]["median_warm_rtf"], .85)
        first = self.root / "run" / HOLDOUT[0] / "outcomes.json"
        outcomes = json.loads(first.read_text())
        outcomes["a"].pop()
        publish_json(first, outcomes)
        with self.assertRaises(ValueError):
            analyze(self.root)

    def test_asr_sensitivity_keeps_original_choices(self):
        def fake_transcript(_, path):
            if path.name.startswith("probe-"):
                return words(DIAGNOSTICS[int(path.stem[-1])])
            return "" if path.name.startswith("target-c") else words(LINES[int(path.stem[-1])])

        with patch("check_replacement_asr.recognizer"), patch("check_replacement_asr.transcribe", fake_transcript):
            score(self.root, self.root / "unused")
        check = json.loads((self.root / "asr-check.json").read_text())
        self.assertEqual(check["disagreements"], 12)
        self.assertEqual(check["aggregate"]["guided"], 0)
        self.assertEqual(check["aggregate"]["uniform"], 0.5)
        self.assertTrue(all(all(row.values()) for row in check["hypothetical_request_changes"].values()))

    def test_changed_choices_fail_replay(self):
        path = self.root / "run" / HOLDOUT[0] / "choices.json"
        data = json.loads(path.read_text())
        data["choices"]["a"]["guided"] = "c"
        publish_json(path, data)
        with self.assertRaisesRegex(ValueError, "differs from replay"):
            analyze(self.root)

    def test_private_key_and_scoring(self):
        export(self.root)
        page = (self.root / "listen.html").read_text(encoding="utf-8")
        self.assertNotIn("REPLACE_SESSION_DATA", page)
        self.assertNotIn("assignments", page)
        key = json.loads((self.root / "private-assignment.json").read_text())
        self.assertEqual(len(key["assignments"]), 8)
        answers = []
        for item in key["assignments"]:
            side = "A" if item["A"] == "guided" else "B"
            answers.append({"resemblance": side, "naturalness": "Tie", "completeness": "Both"})
        path = self.root / "answers.json"
        publish_json(path, {"session": key["session"], "answers": answers})
        self.assertEqual(tally(self.root, path)["resemblance"]["guided"], 8)
        publish_json(path, {"session": "other", "answers": answers})
        with self.assertRaises(ValueError):
            tally(self.root, path)


if __name__ == "__main__":
    unittest.main()
