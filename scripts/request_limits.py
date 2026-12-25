"""Hindsight limits on this fixed candidate pool. Never used for selection."""
import argparse
from itertools import product
from pathlib import Path
import re
from statistics import mean, median

from benchmark_voice import avg, read
from retake_paper_bank import publish_json


def limits(scores, baseline):
    pool = []
    for choices in product('cd', repeat=len(scores)):
        rows = [speaker[k] for speaker,k in zip(scores.values(),choices,strict=True)]
        pool.append(avg(rows))
    by_metric = {}
    for key in ('wer','zip_wer'):
        admissible = [row for row in pool if row[key] <= baseline[key]+1e-10]
        by_metric[key] = dict(eligible=len(admissible),
                              best_cosine=max(r['sim'] for r in admissible),
                              min_error=min(r[key] for r in pool))
    both = [r for r in pool if all(r[k] <= baseline[k]+1e-10 for k in by_metric)]
    return dict(assignments=len(pool), metrics=by_metric, best_unrestricted=max(r['sim'] for r in pool),
                eligible_both=len(both),best_both=max((r['sim'] for r in both),default=None),
                cosine_range_by_speaker={s:abs(c['c']['sim']-c['d']['sim']) for s,c in scores.items()})


def diagnose(root):
    data = read(root/'request-results.json')
    baseline = data['aggregate']['uniform']
    result = limits(data['scores'],baseline)
    timing = read(root/'probe/timing.json')
    if len(timing) != 2*len(data['scores']):
        raise ValueError('Wrong timing matrix')
    seconds = [int(re.search(r'elapsed_ms=(\d+)',line)[1])/1000 for line in timing]
    pairs = [sum(seconds[i:i+2]) for i in range(0,len(seconds),2)]
    result['median_probe_pair_s'] = median(pairs)
    result['mean_probe_pair_s'] = mean(pairs)
    publish_json(root/'hindsight.json',result)
    lines = ['# Candidate pool diagnostic','',
             'This retrospective calculation looks at target outcomes and cannot be used as a policy. '
             f"With two possible requests per speaker there are {result['assignments']} assignments. "
             "The same assignment applies to both scoring lines per speaker. No starter is eligible.",'',
             f"- Uniform mean cosine {baseline['sim']:.5f}",
             f"- Highest attainable mean cosine {result['best_unrestricted']:.5f}",
             f"- Best cosine with Whisper WER at or below uniform {result['metrics']['wer']['best_cosine']:.5f}",
             f"- Best cosine with Zipformer WER at or below uniform {result['metrics']['zip_wer']['best_cosine']:.5f}",
             f"- Assignments meeting both error constraints {result['eligible_both']}",
             f"- Median worker time for two probes {median(pairs):.2f} seconds, excluding ASR",
             '', 'The maximum quantifies remaining headroom only for these particular recordings and targets. '
             'It benefits from knowing the evaluation labels and can exploit measurement noise.']
    (root/'hindsight.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    diagnose(p.parse_args().root)
