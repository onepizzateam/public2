"""Exploratory speaker-conditioned and stop-or-ask policies, scored separately."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from request_fit import read, training_panel
from request_policy import features, inventory, phones, VOWELS, error_counts
from retake_paper_bank import publish_json
from score_retake_pilot import decode_audio, sha256


def profile(audio, text):
    # 25 ms windows and a 10 ms hop. Use relative energy to tolerate gain changes.
    frames = np.lib.stride_tricks.sliding_window_view(audio,400)[::160]
    rms = np.sqrt(np.mean(frames**2,axis=1))
    active = rms > max(1e-6, np.quantile(rms,.9)*.1)
    if not active.any():
        raise ValueError('Silent starter')
    spectrum = abs(np.fft.rfft(frames[active]*np.hanning(400),axis=-1))**2
    spectrum /= np.maximum(1e-10,spectrum.sum(axis=1,keepdims=True))
    energy = np.quantile(rms[active], [.2,.8])
    counts = inventory(phones(text))
    return np.array([sum(counts[p] for p in VOWELS)/(.01*active.sum()),
                     active.mean(), energy[0]/energy[1],
                     *[np.median(spectrum[:,a:b].sum(axis=1)) for a,b in
                       [(2,8),(8,25),(25,75),(75,180)]]], dtype=float)


def starter(bank, clip):
    path = bank / clip['file']
    if sha256(path) != clip['sha256']:
        raise ValueError('Changed starter')
    return profile(decode_audio(path),clip['text'])


def interpolated_weights(model, context):
    # Each training voice supplies two regularized maps from starter states
    # to within-voice text pair preferences. Pool maps near the current context.
    items = list(model.values())
    profiles = np.array([v['context'] for v in items])
    scale = np.maximum(.001, profiles.std(axis=0))
    dist = np.mean(((profiles-context)/scale)**2,axis=1)
    weights = np.exp(-(dist-dist.min())/2)
    return np.average([v['slope'] for v in items],axis=0,weights=weights)


def learn(data):
    model, examples = {}, {}
    for panel, bank in [('development',data/'paper-bank-final'),('second',data/'replacement-v1/bank')]:
        voices = read(bank/'bank.json')['speakers']
        examples.update(training_panel(data,panel))
        for s,clips in voices.items():
            for start,(vectors,truth) in zip('ab',examples[s],strict=True):
                # Dimensionless fixed scales keep inference independent of test statistics.
                scale = np.array([1.,3.,5.,2.,.5,8.,1.,20.,2.]+[.25]*8)
                x,y = [],[]
                for i,j in combinations(sorted(vectors),2):
                    x.append((vectors[i]-vectors[j])/scale)
                    y.append(truth[i]-truth[j])
                x = np.array(x)
                beta = np.linalg.solve(x.T@x + np.eye(x.shape[1]), x.T@np.array(y))/scale
                model[s+start] = dict(context=starter(bank,clips[start]).tolist(),slope=beta.tolist())
    return model


def lock_secondary(root, model):
    # No target files are read. Secondary analysis is outside the primary lock.
    if (root/'secondary.json').exists() or (root/'target.json').exists():
        raise ValueError('Secondary decisions already frozen or targets already scored')
    bank = root/'bank'
    data = read(bank/'bank.json')
    probes = read(root/'probe.json')['scores']
    primary = read(root/'frozen.json')
    contexts = {s:starter(bank,c['a']) for s,c in data['speakers'].items()}
    if set(contexts) & {s[:-1] for s in model}:
        raise ValueError('Training voice reused')
    decisions = {}
    for s,clips in data['speakers'].items():
        rows = probes[s]['a']
        x = {k:features(clips['a']['text'],clips['a']['seconds'],data['probes'],rows,clips[k]['text'])
             for k in 'cd'}
        beta = interpolated_weights(model,contexts[s])
        shared = np.mean([item['slope'] for item in model.values()],axis=0)
        select = lambda coef: max('cd',key=lambda k: float(x[k]@coef))
        acoustic = select(beta)
        request = bool(error_counts(data['probes'],rows))
        decisions[s] = dict(acoustic=acoustic, pooled=select(shared), ask=request,
                            active=primary['decisions'][s]['choices']['repair'] if request else 'a')
    # Keep only decisions. No test voice profiles are saved.
    publish_json(root/'secondary.json',dict(decisions=decisions,primary=sha256(root/'frozen.json'),
                 rule='Ask for the phone repair line on probe phone substitution or deletion. '
                      'Otherwise stop. Compare to the same expected number of random requests.',
                 label='Exploratory, specified during rendering before scoring'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('--train-from',type=Path)
    args = p.parse_args()
    if args.train_from:
        publish_json(args.model,learn(args.train_from))
    lock_secondary(args.root,read(args.model))
