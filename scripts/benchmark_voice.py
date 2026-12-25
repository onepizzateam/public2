"""CPU-only evaluation of existing reference replacement runs. No synthesis."""
import argparse
import json
from pathlib import Path
from statistics import mean
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort

from score_retake_pilot import decode_audio, scorer, sha256
from retake_paper_bank import publish_json

SV = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
MODELS = {
    "ERes": (SV + "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
             "c4947caf150b8502fdd75bbe4089b971ab1ec42e90ee3ba547faca2cde44d9ee"),
    "CAM": (SV + "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
            "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"),
    "ResNet": (SV + "wespeaker_en_voxceleb_resnet34_LM.onnx",
               "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"),
    "DNS": ("https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
            "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"),
    "UTMOS": ("https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx/resolve/"
              "417c324a2fbdaea0ed5db3c719ff108e18b8f019/utmos22_strong.onnx",
              "ece7ddb0999d0f12ffe8d7586b3618b8b6fa89269b5152288e4440d686409f69"),
}


def verified(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return path


def fetch(cache, name):
    url, digest = MODELS[name]
    path = cache / ("eres2net.onnx" if name == "ERes" else url.split("/")[-1])
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        verified(tmp, digest).replace(path)
    return verified(path, digest)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dns_quality(infer, x):
    # Microsoft DNSMOS P.835 non-personalized calibration, 9.01 s windows.
    if not len(x):
        raise ValueError("Empty audio")
    n = 144160
    while len(x) < n:
        x = np.tile(x, 2)
    raw = np.array([infer(x[i:i+n]).flatten() for i in range(0, len(x)-n+1, 16000)])
    return float(np.mean(np.polyval([-0.06766283, 1.11546468, 0.04602535], raw[:, 2])))


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    engine = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return lambda x: engine.run(None, {engine.get_inputs()[0].name: x[None]})[0]


def evaluators(cache):
    return ({k: scorer(fetch(cache, k)) for k in ("ERes", "CAM", "ResNet")},
            session(fetch(cache, "UTMOS")), session(fetch(cache, "DNS")))


def measure(models, anchors, speaker, wav):
    embedders, utmos, dns = models
    x = decode_audio(wav)
    scores = {"UTMOS": float(utmos(x).item()), "DNS": dns_quality(dns, x)}
    for key, embed in embedders.items():
        v = embed(wav)
        sims = {s: float(v @ refs[key]) for s, refs in anchors.items()}
        scores[key] = sims[speaker]
        if len(sims) > 1:
            scores[key + "_margin"] = sims[speaker] - max(v for s, v in sims.items() if s != speaker)
    if not all(np.isfinite(v) for v in scores.values()):
        raise ValueError("Non-finite score")
    return scores


def avg(rows):
    rows = list(rows)
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def panel(models, bank, run, dev=False):
    manifest = bank / "bank.json"
    data = read(manifest)
    anchors = {}
    for speaker, clips in data["speakers"].items():
        anchor = verified(bank / clips["anchor"]["file"], clips["anchor"]["sha256"])
        anchors[speaker] = {k: embed(anchor) for k, embed in models[0].items()}
    if len(anchors) != 4 or len(data["targets"]) != 3:
        raise ValueError("Expected four speakers and three scoring lines")
    results, details = {}, {}
    for speaker in anchors:
        folder = run / speaker
        if dev:
            report = read(folder / "report.json")
            decisions = report["decisions"]
            cells = report["targets"]
            binding = report
        else:
            decisions = read(folder / "choices.json")["choices"]
            cells = read(folder / "outcomes.json")
            binding = read(run / "protocol.json")
        verified(manifest, binding["bank_sha256"])
        sources = {}
        details[speaker] = {}
        for key in "abcd":
            tag = key * 2 if dev else key
            rows = []
            if len(cells[tag]) != 3:
                raise ValueError("Incomplete target matrix")
            for i, row in enumerate(cells[tag]):
                wav = verified(folder / f"target-{tag}-{i}.wav", row["wav_sha256" if dev else "sha256"])
                values = measure(models, anchors, speaker, wav)
                if abs(values["ERes"] - row["cosine"]) > 0.0001:
                    raise ValueError("Anchor score mismatch")
                rows.append(values)
            details[speaker][key] = rows
            sources[key] = avg(rows)
        policies = {"keep": avg([sources["a"], sources["b"]]), "fixed": sources["c"],
                    "uniform": avg([sources["c"], sources["d"]])}
        for rule in ("coverage", "guided"):
            picks = [decisions[s][rule + "_single"][0] if dev else decisions[s][rule] for s in "ab"]
            if not set(picks) <= {"c", "d"}:
                raise ValueError("Invalid requested reference")
            policies[rule] = avg(sources[k] for k in picks)
        results[speaker] = policies
        print("Checked", speaker, flush=True)
    aggregate = {k: avg(v[k] for v in results.values()) for k in policies}
    return dict(aggregate=aggregate, speakers=results, per_render=details,
                weights={k: v[1] for k, v in MODELS.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--dev-bank", type=Path)
    args = parser.parse_args()
    result = panel(evaluators(args.cache), args.dev_bank or args.root / "bank",
                   args.root if args.dev_bank else args.root / "run", bool(args.dev_bank))
    publish_json(args.root / "voice-bench.json", result)
    print(json.dumps(result["aggregate"], indent=2))
