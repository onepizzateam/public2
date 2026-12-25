"""Fit and freeze a sentence acquisition model before any scoring renders."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

import request_policy
from request_policy import decide, features, fit
from retake_paper_bank import publish_json
from score_retake_pilot import sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def training_panel(data, panel):
    examples = {}
    dev = panel == 'development'
    bank = data / ('paper-bank-final' if dev else 'replacement-v1/bank') / 'bank.json'
    run = data / ('paper-moss-scored' if dev else 'replacement-v1')
    manifest = read(bank)
    measured = read(run / 'voice-bench.json')['per_render']
    for s, clips in manifest['speakers'].items():
        probes = read(run / s / 'report.json' if dev else run / 'run' / s / 'choices.json')['probes']
        examples[s] = []
        truth = {k: mean(row[m] for row in rows for m in ['ERes','CAM','ResNet'])
                 for k,rows in measured[s].items()}
        for start in 'ab':
            probe = probes[start*2 if dev else start]
            x = {key: features(clips[start]['text'], clips[start]['seconds'], manifest['probes'],
                               probe, clips[key]['text']) for key in 'abcd' if key != start}
            examples[s].append((x,truth))
    return examples


def train(data):
    first = training_panel(data,'development')
    second = training_panel(data,'replacement')
    if set(first) & set(second):
        raise ValueError('Duplicated training voices')
    examples = {**first,**second}
    cv = {}
    for speaker, states in examples.items():
        weights = fit({s:rows for s,rows in examples.items() if s != speaker})
        cv[speaker] = {}
        for name, fn in [('paired',lambda x:x @ weights), ('repair',lambda x:x[0]),
                         ('voiced_gain',lambda x:x[1])]:
            differences = []
            for vectors,truth in states:
                delta = fn(vectors['c']) - fn(vectors['d'])
                differences.append(float(np.sign(delta)) * (truth['c'] - truth['d']) / 2)
            cv[speaker][name] = mean(differences)
    weights = fit(examples)
    return dict(weights=weights.tolist(), training_speakers=list(examples),
                cv_delta_vs_uniform=cv, cv_means={k:mean(x[k] for x in cv.values()) for k in cv[speaker]},
                description='Within-speaker paired ridge. Equal speaker weights, alpha 16. '
                            'Response is mean ERes2Net, CAM++ and ResNet34-LM anchor cosine. '
                            'CV ties average alternatives. No test labels or candidate acoustics.')


def freeze(root, model):
    path = root / 'frozen.json'
    if path.exists() or (root / 'target').exists():
        raise ValueError('This panel is already locked or scored')
    bank, probes = root / 'bank/bank.json', root / 'probe.json'
    manifest = read(bank)
    speakers = list(manifest['speakers'])
    if set(speakers) & set(model['training_speakers']):
        raise ValueError('Speaker overlap')
    records = read(probes)['scores']
    weights = np.array(model['weights'])
    decisions = {}
    for index, s in enumerate(speakers):
        clips = manifest['speakers'][s]
        candidates = {k:clips[k]['text'] for k in 'cd'}

        def choose(who, rows):
            starter = manifest['speakers'][who]['a']
            return decide(starter['text'],starter['seconds'],manifest['probes'],rows,candidates,weights)
        start = perf_counter()
        choices, scores = choose(s, records[s]['a'])
        ms = 1000 * (perf_counter() - start)
        other = speakers[(index+1) % len(speakers)]
        choices['swapped'] = choose(other, records[other]['a'])[0]['paired']
        perfect = [dict(transcript=t, errors=0, words=len(t.split())) for t in manifest['probes']]
        choices['no_errors'] = choose(s, perfect)[0]['paired']
        decisions[s] = dict(choices=choices, scores=scores, selection_ms=ms)
    publish_json(path, dict(bank=sha256(bank), probes=sha256(probes), model=model,
                 policy_sha256=sha256(Path(request_policy.__file__)), decisions=decisions,
                 primary='paired minus uniform in speaker-mean three-encoder cosine',
                 guardrail='Whisper word error rate must not increase over uniform',
                 controls=['fixed','coverage','phone_coverage','original','keep'],
                 secondary=['repair','voiced_gain','swapped','no_errors'],
                 inference='Exact two-sided sign-flip test, one contrast per speaker, alpha .05'))
    print('Locked', len(decisions), 'requests', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='mode', required=True)
    for mode in ('train','freeze'):
        sub = subs.add_parser(mode)
        sub.add_argument('root',type=Path)
        sub.add_argument('model',type=Path)
    args = cli.parse_args()
    if args.mode == 'train':
        model = train(args.root)
        publish_json(args.model, model)
        print(model['cv_means'])
    else:
        freeze(args.root,read(args.model))
