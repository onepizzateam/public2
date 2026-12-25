"""Exploratory counterfactual acquisition with the starter as an explicit option."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np

from request_policy import features, fit
from request_fit import read
from benchmark_voice import avg
from retake_paper_bank import publish_json
from run_retake_paper import acquisition

PANELS = ('dev','holdout','fresh')


def payoff(data, panel):
    if panel=='fresh':
        cells = read(data/'request-v2/request-results.json')['scores']
        return {s:{k:dict(sim=v['sim'],wer=v['wer'],zip_wer=v['zip_wer']) for k,v in rows.items()}
                for s,rows in cells.items()}
    dev = panel=='dev'
    root = data/('paper-moss-scored' if dev else 'replacement-v1')
    run = root if dev else root/'run'
    bank = data/'paper-bank-final' if dev else root/'bank'
    from benchmark_completion import independent_metrics
    transcripts = read(run/'zipformer-transcripts.json')
    targets = read(bank/'bank.json')['targets']
    result = {}
    for s, values in read(root/'voice-bench.json')['per_render'].items():
        results = read(run/s/('report.json' if dev else 'outcomes.json'))
        cells = results['targets'] if dev else results
        result[s] = {}
        for k, rows in values.items():
            tag = k*2 if dev else k
            n = sum(row['words'] for row in cells[tag])
            z = 0
            for i, text in enumerate(targets):
                entry = transcripts[f'{s}/target-{tag}-{i}.wav']
                if entry['sha256'] != cells[tag][i]['wav_sha256' if dev else 'sha256']:
                    raise ValueError('Unexpected ASR file')
                z += independent_metrics(text,entry['text'])['errors']
            result[s][k] = dict(sim=mean(r[m] for r in rows for m in ('ERes','CAM','ResNet')),
                                wer=sum(row['errors'] for row in cells[tag])/n,zip_wer=z/n)
    return result


def states(data, panel):
    dev = panel=='dev'
    bank = data/({'dev':'paper-bank-final','holdout':'replacement-v1/bank','fresh':'request-v2/bank'}[panel])
    manifest = read(bank/'bank.json')
    signals = read(data/'request-v2/signals.json')
    out = {}
    for s, clips in manifest['speakers'].items():
        if dev:
            probes = read(data/'paper-moss-scored'/s/'report.json')['probes']
        elif panel=='holdout':
            probes = read(data/'replacement-v1/run'/s/'choices.json')['probes']
        else:
            probes = read(data/'request-v2/probe.json')['scores'][s]
        out[s] = {}
        for start,signal in signals[s].items():
            starter = clips[start]
            rows = probes[start*2 if dev else start]
            x = {k:features(starter['text'],starter['seconds'],manifest['probes'],rows,clips[k]['text'])
                 for k in clips if k in ('acd' if panel=='fresh' else 'abcd')}
            a,b = signal['anchor']
            status = np.array([mean([a,b]),abs(a-b),signal['consistency'],
                               sum(r['errors'] for r in rows)/sum(r['words'] for r in rows),
                               sum(r['deletions'] for r in rows)/sum(r['words'] for r in rows),
                               starter['seconds']])
            coverage,original = acquisition({k:clips[k]['text'] for k in 'cd'}, starter['text'],
                                             rows,manifest['probes'])
            out[s][start] = (x,status,coverage,original)
    return out


def learn(train, outcomes):
    examples = {}
    contexts, delta, weights = [],[],[]
    for s, starters in train.items():
        examples[s] = []
        y = outcomes[s]
        for start,(vectors,status,_,_) in starters.items():
            examples[s].append(({k:v for k,v in vectors.items() if k!=start},{k:r['sim'] for k,r in y.items()}))
            for k in 'cd':
                contexts.append(np.r_[status, vectors[k]-vectors[start]])
                delta.append([y[k][m]-y[start][m] for m in ('sim','wer')])
                weights.append(1/(2*len(starters)))
    mu = np.average(contexts,axis=0,weights=weights)
    scale = np.sqrt(np.average((contexts-mu)**2,axis=0,weights=weights)+1e-6)
    x = np.column_stack((np.ones(len(contexts)), (contexts-mu)/scale))
    reg = np.eye(x.shape[1])*16
    reg[0,0] = 0
    beta = np.linalg.solve((x.T*weights)@x+reg, (x.T*weights)@delta)
    # Estimate reference reliability using starter-referenced probe similarity only.
    cutoff = np.quantile([status[0] for starters in train.values()
                          for _, status, _, _ in starters.values()], [.25,.5,.75])
    return fit(examples),mu,scale,beta,cutoff


def predict(model, state, start):
    ranker,mu,scale,beta,cutoff = model
    x,status,coverage,original = state
    values = {k:np.r_[1.,(np.r_[status,x[k]-x[start]]-mu)/scale]@beta for k in 'cd'}
    ranked = max('cd',key=lambda k:x[k]@ranker)
    fast = max('cd',key=lambda k:x[k][1:]@ranker[1:])
    best = max('cd',key=lambda k:values[k][0])
    safe = max([k for k in 'cd' if values[k][1]<=0 and values[k][0]>0],
               default=start,key=lambda k:values[k][0])
    result = dict(keep=start,uniform='random',fixed='c',coverage=coverage,original=original,paired=ranked,fast=fast,
                value=best if values[best][0]>0 else start,guarded=safe,
                gate_uniform='random' if safe!=start else start,
                gate_coverage=coverage if safe!=start else start,
                gate_paired=ranked if safe!=start else start)
    for q,threshold in zip((25,50,75),cutoff,strict=True):
        for method,choice in [('paired',ranked),('coverage',coverage),('uniform','random'),('fixed','c')]:
            result[f'q{q}_{method}'] = choice if status[0] < threshold else start
    return result


def run(data):
    observations = {p:states(data,p) for p in PANELS}
    outcomes = {p:payoff(data,p) for p in PANELS}
    results = {}
    changed, count = 0, 0
    for p in PANELS:
        train = {s:v for q in PANELS if q!=p for s,v in observations[q].items()}
        if set(train)&set(observations[p]):
            raise ValueError('Panel overlap')
        y = {s:v for q in PANELS if q!=p for s,v in outcomes[q].items()}
        model = learn(train,y)
        for s, starters in observations[p].items():
            by_start = {}
            for start,state in starters.items():
                choices = predict(model,state,start)
                changed += int(choices['paired'] != choices['fast'])
                count += 1
                scores = outcomes[p][s]
                by_start[start] = {name:dict(**(avg([scores['c'],scores['d']]) if k=='random' else scores[k]),
                                            ask=float(k!=start)) for name,k in choices.items()}
            results[s] = {name:avg(v[name] for v in by_start.values()) for name in choices}
    report = {}
    for p, group in [('all',results),*observations.items()]:
        report[p] = {k:avg(results[s][k] for s in group) for k in choices}
    root = data/'request-v2'
    publish_json(root/'value.json',dict(aggregate=report,speakers=results,fast_changes=changed,states=count))
    lines = ['# Exploratory transfer across three panels','',
             'This analysis was designed after viewing all three panels. Each fold fits on the other two '
             'panels only. Sixteen speakers contribute equally, averaging starts within speaker. The panels '
             'differ in prompts, render batches and starter counts. This is a sensitivity analysis.',
             '', 'Value predicts changes in similarity and Whisper error from starter probe fidelity, '
             'probe agreement, transcript errors, starter length and candidate-minus-starter text features. '
             'It asks for the highest predicted positive similarity gain. Guarded also requires predicted '
             'non-increasing word error. The gate controls ask the same speakers with simpler choices. '
             'Paired is refit separately in each fold. Fast applies its weights with the phone repair '
             'term zeroed, requiring no generated probes at inference. Zipformer is excluded from both training targets.',
             '', f"Removing the probe feature changed {changed}/{count} requests.",
             '', 'The q25, q50 and q75 sensitivity checks were added after seeing poor transfer of the '
             'value predictor. They ask when the mean similarity between starter and its two synthesized '
             'probes falls below the corresponding percentile in the training panels. All three are '
             'reported to expose dependence on the threshold. Counting starter states rather than '
             'speakers in calibration gives earlier panels proportionally more weight.']
    for p, rows in report.items():
        lines += ['', '## '+p,'','| Rule | Similarity | Whisper WER | Zipformer WER | Ask rate |',
                  '|---|---:|---:|---:|---:|']
        for k,r in rows.items():
            lines.append(f"| {k} | {r['sim']:.4f} | {r['wer']:.2%} | {r['zip_wer']:.2%} | {r['ask']:.2%} |")
    (root/'value.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('data',type=Path)
    run(cli.parse_args().data)
