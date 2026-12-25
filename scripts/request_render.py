"""Render same-speaker acquisition contrasts in two CPU batches."""
import argparse
import json
from pathlib import Path
from retake_paper_bank import lock, publish_json
from run_retake_paper import Moss, make_evaluator
from score_retake_pilot import sha256

SPEAKERS = ('6829','2830','4446','1320','5142','6930','8455','8463')
PROBES = ('She dropped her keys near the front door.', 'We should check the map again.')
TARGETS = ('Can you bring the green jacket upstairs?', 'I left three messages before the meeting ended.')


def render(root, worker, models, verifier, archive, stage):
    bank = root / 'bank'
    if not bank.exists():
        lock(archive, bank, speakers=SPEAKERS, probes=PROBES, targets=TARGETS,
             protocol='retake-cpu-request-v2')
    manifest = bank / 'bank.json'
    data = json.loads(manifest.read_text())
    if (tuple(data['speakers']) != SPEAKERS or tuple(data['targets']) != TARGETS
            or tuple(data['probes']) != PROBES):
        raise ValueError('Unexpected speaker or prompt panel')
    if stage == 'target':
        frozen = json.loads((root / 'frozen.json').read_text())
        if frozen['bank'] != sha256(manifest) or frozen['probes'] != sha256(root / 'probe.json'):
            raise ValueError('Decisions must match bank and probes')
    folder = root / stage
    folder.mkdir(exist_ok=True)
    keys, lines = ('a', PROBES) if stage == 'probe' else ('acd', TARGETS)
    clips, jobs = {}, []
    for s, items in data['speakers'].items():
        for k in keys:
            clip = items[k]
            path = bank / clip['file']
            if sha256(path) != clip['sha256']:
                raise ValueError('Changed source')
            clips[s+k] = dict(path=path)
            for i, text in enumerate(lines):
                jobs.append(((s+k, s+k), text, folder / f'{s}-{k}-{i}.wav'))
    engine = Moss(worker, models, clips)
    if stage == 'target' and engine.identity != json.loads((root / 'probe.json').read_text())['engine']:
        raise ValueError('Engine mismatch')
    if not (folder / 'timing.json').exists():
        timing = []
        for offset in range(0,len(jobs),16):
            batch = jobs[offset:offset+16]
            checkpoint = folder / f'chunk-{offset}.json'
            if not checkpoint.exists():
                lines_out = engine.render_batch(batch, None)
                if len(lines_out) != len(batch) or any(not j[2].exists() for j in batch):
                    raise ValueError('Incomplete CPU chunk')
                publish_json(checkpoint, lines_out)
            timing.extend(json.loads(checkpoint.read_text()))
            print(stage, len(timing), '/', len(jobs), flush=True)
        if len(timing) != len(jobs) or any(not job[2].exists() for job in jobs):
            raise ValueError('Incomplete render batch')
        publish_json(folder / 'timing.json', timing)
    print(stage, 'rendered', len(jobs), flush=True)
    embed, evaluate = make_evaluator(verifier)
    scores = {}
    for s, items in data['speakers'].items():
        refs = {}
        if stage == 'target':
            anchor = bank / items['anchor']['file']
            if sha256(anchor) != items['anchor']['sha256']:
                raise ValueError('Changed anchor')
            refs['anchor'] = embed(anchor)
        scores[s] = {}
        for k in keys:
            rows = []
            for i, text in enumerate(lines):
                wav = folder / f'{s}-{k}-{i}.wav'
                row = evaluate(wav, text, refs)
                if row['failed'] or (refs and row['cosine'] is None):
                    raise ValueError('Unscorable output')
                rows.append(dict(**row, sha256=sha256(wav)))
            scores[s][k] = rows
    publish_json(root / f'{stage}.json', dict(engine=engine.identity, scores=scores))
    print(stage, 'scored', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'worker', 'models', 'verifier', 'archive'):
        p.add_argument(key, type=Path)
    p.add_argument('stage', choices=['probe', 'target'])
    render(**vars(p.parse_args()))
