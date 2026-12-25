"""Post hoc acquisition after a clipped output, with identical retry rules."""
import argparse
from pathlib import Path
from benchmark_completion import independent_metrics, choose, transcripts
from benchmark_voice import avg, read
from request_value import PANELS, states, payoff, learn, predict
from retake_paper_bank import publish_json


def recordings(data,panel):
    dev, fresh = panel=='dev', panel=='fresh'
    root = data / dict(dev='paper-moss-scored',holdout='replacement-v1',fresh='request-v2')[panel]
    run = root if dev else root/('target' if fresh else 'run')
    bank = read((data/'paper-bank-final' if dev else root/'bank')/'bank.json')
    zip_rows = transcripts(run,data/'zipformer-small.tar.bz2','*.wav' if fresh else '*/target-*.wav')
    metrics = read(root/'voice-bench.json')['per_render'] if not fresh else None
    results = {}
    for s in bank['speakers']:
        if fresh:
            cells = read(root/'target.json')['scores'][s]
        elif dev:
            cells = read(run/s/'report.json')['targets']
        else:
            cells = read(run/s/'outcomes.json')
        results[s] = {}
        for key in ('acd' if fresh else 'abcd'):
            tag = key*2 if dev else key
            values = []
            for i,(text,row) in enumerate(zip(bank['targets'],cells[tag],strict=True)):
                name = f'{s}-{key}-{i}.wav' if fresh else f'{s}/target-{tag}-{i}.wav'
                zip_row = zip_rows[name]
                if zip_row['sha256'] != row['wav_sha256' if dev else 'sha256']:
                    raise ValueError('Wrong ASR cache')
                if metrics is not None and abs(metrics[s][key][i]['ERes']-row['cosine'])>1e-4:
                    raise ValueError('Wrong similarity')
                values.append((text,row['transcript'],dict(errors=row['errors'],words=row['words'],
                              zip_errors=independent_metrics(text,zip_row['text'])['errors'],
                              eres=row['cosine'])))
            results[s][key] = values
    return results


def retry(starter,alternate):
    rows = []
    for a,b in zip(starter,alternate,strict=True):
        if a[0]!=b[0]:
            raise ValueError('Mismatched target texts')
        pos,flagged = choose(a[0],a[1],b[1]) if alternate is not starter else (0,False)
        rows.append(dict(**(a,b)[pos][2],trigger=int(flagged),switch=pos))
    result = avg(rows)
    result['ask'] = float(any(r['trigger'] for r in rows))
    result['wer'] = result['errors']/result['words']
    result['zip_wer'] = result['zip_errors']/result['words']
    return result


def run(data):
    panels = {p:states(data,p) for p in PANELS}
    outcomes = {p:payoff(data,p) for p in PANELS}
    results = {}
    for p in PANELS:
        audio = recordings(data,p)
        train = {s:v for q in PANELS if q!=p for s,v in panels[q].items()}
        y = {s:v for q in PANELS if q!=p for s,v in outcomes[q].items()}
        if set(train)&set(panels[p]):
            raise ValueError('Speaker leaked')
        model = learn(train,y)
        for s,starters in panels[p].items():
            starts = []
            for start,state in starters.items():
                selections = predict(model,state,start)
                row = {}
                for name in ('keep','uniform','fixed','coverage','original','paired','fast'):
                    keys = 'cd' if name=='uniform' else selections[name]
                    row[name] = avg(retry(audio[s][start],audio[s][key]) for key in keys)
                starts.append(row)
            results[s] = {k:avg(row[k] for row in starts) for k in starts[0]}
    tables = {}
    lines = ['# Conditional backup acquisition','',
             'Exploratory replay after the three panels were scored. The starter remains available. '
             'Whisper triggers a backup when an output is short and the final word differs. '
             'The selected recording is requested at most once per starter and reused for flagged lines. '
             'Only an alternate that recovers the expected last word replaces the original. '
             'All backup rules have identical opportunities. A ranking is computed from enrollment '
             'information only, excluding target outcomes. Paired is trained on the other two panels.',
             '', 'Zipformer scores independently. Whisper WER is selection-biased. ERes2Net is a single '
             'similarity metric available for each output across all panels. Speakers are equally '
             'weighted after averaging starting states. Ask rate depends on how many lines were tested. '
             'An observed cost of zero for unflagged sessions assumes lazy evaluation of the request model. '
             'This replay excludes the time spent obtaining and processing a backup.']
    for panel,group in [('all',results),*panels.items()]:
        tables[panel] = {k:avg(results[s][k] for s in group) for k in results[next(iter(group))]}
        lines += ['', '## '+panel,'','| Requester | ERes2Net | Whisper WER | Zipformer WER | Ask rate | Switched lines |',
                  '|---|---:|---:|---:|---:|---:|']
        for k,r in tables[panel].items():
            lines.append(f"| {k} | {r['eres']:.4f} | {r['wer']:.2%} | {r['zip_wer']:.2%} | {r['ask']:.2%} | {r['switch']:.2%} |")
    root = data/'request-v2'
    publish_json(root/'backup.json',dict(aggregate=tables,speakers=results))
    (root/'backup.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('data',type=Path)
    run(cli.parse_args().data)
