"""Extract starter-only probe fidelity for post hoc panel transfer tests."""
import argparse
from pathlib import Path
from benchmark_voice import fetch, verified, read
from retake_paper_bank import publish_json
from score_retake_pilot import scorer


def gather(data):
    embed = scorer(fetch(data,'ERes'))
    result = {}
    for panel, bank, run in [('dev',data/'paper-bank-final',data/'paper-moss-scored'),
                             ('holdout',data/'replacement-v1/bank',data/'replacement-v1/run'),
                             ('fresh',data/'request-v2/bank',data/'request-v2/probe')]:
        for speaker, clips in read(bank/'bank.json')['speakers'].items():
            if speaker in result:
                raise ValueError('Repeated speaker')
            result[speaker] = {}
            for k in ('a' if panel=='fresh' else 'ab'):
                anchor = embed(verified(bank/clips[k]['file'], clips[k]['sha256']))
                if panel=='fresh':
                    paths = [run/f'{speaker}-{k}-{i}.wav' for i in range(2)]
                    rows = read(run.parent/'probe.json')['scores'][speaker][k]
                else:
                    tag = k*2 if panel=='dev' else k
                    paths = [run/speaker/f'probe-{tag}-{i}.wav' for i in range(2)]
                    rows = read(run/speaker/('report.json' if panel=='dev' else 'choices.json'))['probes'][tag]
                embeddings = [embed(verified(path,row['wav_sha256' if panel=='dev' else 'sha256']))
                              for path,row in zip(paths,rows,strict=True)]
                result[speaker][k] = dict(anchor=[float(anchor@v) for v in embeddings],
                                          consistency=float(embeddings[0]@embeddings[1]))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    data = p.parse_args().data
    publish_json(data/'request-v2/signals.json',gather(data))
