"""Remove starter-dependent features and swap starter contexts on prior panels."""
import sys
from pathlib import Path
import numpy as np

from request_value import PANELS, payoff, states, learn
from request_policy import fit, features, phones, inventory
from benchmark_voice import avg, read
from retake_paper_bank import publish_json


def text_only(text):
    # Candidate composition and length only. No starter or recording metadata.
    x = features('',1.,[],[],text)
    return np.r_[inventory(phones(text)).total(),x[5:13]]


def audit(data):
    panels = {p:states(data,p) for p in PANELS}
    outcomes = {p:payoff(data,p) for p in PANELS}
    banks = {p:read(data/path/'bank.json')['speakers'] for p,path in
             zip(PANELS,['paper-bank-final','replacement-v1/bank','request-v2/bank'])}
    results = {}
    changes = []
    for p in PANELS:
        train = {s:v for q in PANELS if q!=p for s,v in panels[q].items()}
        y = {s:v for q in PANELS if q!=p for s,v in outcomes[q].items()}
        paired = learn(train,y)[0][1:]
        examples = {}
        for q in PANELS:
            if q==p:
                continue
            for s,starts in panels[q].items():
                examples[s] = [({k:text_only(banks[q][s][k]['text']) for k in row[0] if k!=start},
                                {k:r['sim'] for k,r in y[s].items()}) for start,row in starts.items()]
        simple = fit(examples)
        for s,starts in panels[p].items():
            candidates = {k:banks[p][s][k]['text'] for k in 'cd'}
            def rank(starter):
                return max('cd',key=lambda k:features(starter['text'],starter['seconds'],[],[],
                                                        candidates[k])[1:]@paired)
            own = [rank(banks[p][s][k]) for k in starts]
            others = [rank(banks[p][other][k]) for other,v in panels[p].items() if other!=s for k in v]
            changes.append(sum(a!=b for a in own for b in others)/(len(own)*len(others)))
            picks = dict(paired=own,swapped=others,
                         text_only=[max('cd',key=lambda k:text_only(candidates[k])@simple)])
            results[s] = {method:avg(outcomes[p][s][k] for k in choices) for method,choices in picks.items()}
    summary = {k:avg(r[k] for r in results.values()) for k in ('paired','swapped','text_only')}
    publish_json(data/'arctic-v1/controls.json',dict(speakers=results,aggregate=summary,
                 swap_change_rate=float(np.mean(changes))))
    print(summary, np.mean(changes))


if __name__=='__main__':
    audit(Path(sys.argv[1]))
