"""Score frozen pre-recording requests with independent real anchors."""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np

from benchmark_voice import avg, fetch, verified
from benchmark_completion import independent_metrics
from check_replacement_asr import recognizer, transcribe
from request_fit import read
from request_render import SPEAKERS, TARGETS
from retake_paper_bank import publish_json
from score_retake_pilot import scorer, sha256

METRICS = ('ERes', 'CAM', 'ResNet')


def sign_flip(deltas):
    observed = abs(sum(deltas))
    count = sum(abs(sum(s*d for s,d in zip(signs,deltas))) >= observed - 1e-12
                for signs in product((-1,1), repeat=len(deltas)))
    return count / 2**len(deltas)


def measure(root, cache):
    frozen = read(root / 'frozen.json')
    bank = read(verified(root / 'bank/bank.json', frozen['bank']))
    probes = read(verified(root / 'probe.json', frozen['probes']))
    target = read(root / 'target.json')
    if probes['engine'] != target['engine'] or set(frozen['decisions']) != set(SPEAKERS):
        raise ValueError('Panel or engine mismatch')
    extra = {name:scorer(fetch(cache,name)) for name in METRICS[1:]}
    asr = recognizer(cache / 'zipformer-small.tar.bz2')
    results = {}
    for s in SPEAKERS:
        recordings = bank['speakers'][s]
        anchor = recordings['anchor']
        reference = verified(root / 'bank' / anchor['file'], anchor['sha256'])
        anchors = {k:fn(reference) for k,fn in extra.items()}
        cells = {}
        for k in 'acd':
            scores = []
            for i, (text,row) in enumerate(zip(TARGETS,target['scores'][s][k],strict=True)):
                wav = verified(root / 'target' / f'{s}-{k}-{i}.wav', row['sha256'])
                values = {key:float(anchors[key] @ fn(wav)) for key,fn in extra.items()}
                values['ERes'] = row['cosine']
                values['sim'] = mean(values.values())
                independent = independent_metrics(text, transcribe(asr,wav))
                values.update(words=row['words'], errors=row['errors'], deletions=row['deletions'],
                              zip_errors=independent['errors'])
                scores.append(values)
            cell = avg(scores)
            cell.update(wer=cell['errors']/cell['words'], zip_wer=cell['zip_errors']/cell['words'],
                        seconds=0. if k=='a' else recordings[k]['seconds'])
            cells[k] = cell
        results[s] = cells
        print('Checked',s,flush=True)
    return results


def summarize(decisions, results):
    speakers = {}
    for s, cells in results.items():
        if set(cells) != set('acd') or any(not np.isfinite(list(c.values())).all() for c in cells.values()):
            raise ValueError('Bad score matrix')
        choices = decisions[s]['choices']
        if any(k not in ('a' if name=='keep' else 'cd') for name,k in choices.items()):
            raise ValueError('Unexpected choice')
        policies = {name:cells[k] for name,k in choices.items()}
        policies['uniform'] = avg([cells['c'],cells['d']])
        speakers[s] = policies
    aggregate = {name:avg(s[name] for s in speakers.values()) for name in policies}
    contrasts = {}
    for name in aggregate:
        if name == 'paired':
            continue
        delta = [s['paired']['sim'] - s[name]['sim'] for s in speakers.values()]
        contrasts[name] = dict(delta=mean(delta), wins=sum(x>1e-10 for x in delta),
                               ties=sum(abs(x)<=1e-10 for x in delta), p=sign_flip(delta))
    return aggregate, contrasts


def secondary_summary(decisions, scores):
    asked = sum(d['ask'] for d in decisions.values())
    policy_rows = {}
    for speaker, cells in scores.items():
        d = decisions[speaker]
        uniform = avg([cells['c'],cells['d']])
        rows = {k:cells[d[k]] for k in ('acoustic','pooled','active')}
        rows['same_gate_uniform'] = uniform if d['ask'] else cells['a']
        rows['same_gate_fixed'] = cells['c'] if d['ask'] else cells['a']
        rows['same_budget_random'] = avg([uniform]*asked + [cells['a']]*(len(scores)-asked))
        policy_rows[speaker] = rows
    return {k:avg(v[k] for v in policy_rows.values()) for k in rows}


def report(root, scores):
    frozen = read(root / 'frozen.json')
    decisions = frozen['decisions']
    aggregate, contrasts = summarize(decisions,scores)
    primary = contrasts['uniform']
    guard = aggregate['paired']['wer'] <= aggregate['uniform']['wer'] + 1e-10
    passes = primary['p'] < .05 and primary['delta'] > 0 and guard
    secondary = read(root/'secondary.json')
    verified(root/'frozen.json', secondary['primary'])
    extra = secondary_summary(secondary['decisions'],scores)
    publish_json(root / 'request-results.json', dict(scores=scores, aggregate=aggregate, contrasts=contrasts,
                 secondary=extra, secondary_sha256=sha256(root/'secondary.json'),
                 guardrail=guard, primary_pass=passes, frozen_sha256=sha256(root / 'frozen.json')))
    lines = ['# CPU sentence acquisition on eight new voices','',
             'The locked primary contrast compares the paired predictor against random acquisition. '
             'Uniform averages both alternatives exactly. One independent unit per speaker. '
             'Each speaker has one starter, two diagnostic sentences, two possible reads, '
             'two new scoring sentences and a separate real anchor. All policies reuse the same 48 target renders.',
             '', '| Policy | Mean cosine | ERes2Net | CAM++ | ResNet34 | Whisper WER | Zipformer WER | Added seconds |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in aggregate.items():
        lines.append(f"| {name} | {r['sim']:.4f} | {r['ERes']:.4f} | {r['CAM']:.4f} | {r['ResNet']:.4f} | "
                     f"{r['wer']:.2%} | {r['zip_wer']:.2%} | {r['seconds']:.2f} |")
    lines += ['',f"Paired minus uniform was {primary['delta']:+.5f} with exact two-sided sign-flip "
              f"p = {primary['p']:.4f}. Whisper guardrail {'passed' if guard else 'failed'}. "
              f"The locked success criterion {'was met' if passes else 'was not met'}. "
              "The test assumes exchangeable signs under the null. No secondary contrast is confirmatory.",'',
              '| Paired compared with | Mean difference | Wins | Ties |','|---|---:|---:|---:|']
    for name,c in contrasts.items():
        lines.append(f"| {name} | {c['delta']:+.5f} | {c['wins']} | {c['ties']} |")
    lines += ['', '## What changed the request?', '']
    for name in ('original','phone_coverage','repair','voiced_gain','no_errors','swapped'):
        changes = sum(row['choices'][name] != row['choices']['paired'] for row in decisions.values())
        lines.append(f"- {name} differed from paired on {changes}/{len(decisions)} speakers.")
    lines += ['', '## Separate exploratory comparisons', '',
              'These decisions were saved during rendering before outcome scoring. The acoustic policy '
              'weights training examples by starter acoustics. Pooled removes that weighting. '
              'Active asks only after a phone substitution or deletion and chooses the repair line. '
              'Same-gate controls ask the same users. The budget control averages random assignments '
              'of the same number of requests. Actual durations may differ.', '',
              '| Method | Mean cosine | Whisper WER | Zipformer WER | Added seconds |',
              '|---|---:|---:|---:|---:|']
    for name, row in extra.items():
        lines.append(f"| {name} | {row['sim']:.4f} | {row['wer']:.2%} | {row['zip_wer']:.2%} | {row['seconds']:.2f} |")
    timing = median(list(d['selection_ms'] for d in decisions.values())[1:])
    lines += ['',f"Median warm request time was {timing:.2f} ms, excluding two synthesis probes and ASR. "
              "Fixed, character coverage, phone coverage and voiced gain can all skip the probes. "
              "The swapped condition substitutes the next speaker's starter and diagnostic transcript. "
              "The no_errors condition assumes perfectly recognized probes. "
              "This evaluates requests among archived, matched utterances on one English corpus and one "
              "frozen synthesizer. Actual response behavior, human preference and other languages remain untested."]
    (root / 'request-results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('cache',type=Path)
    args = p.parse_args()
    report(args.root,measure(args.root,args.cache))
