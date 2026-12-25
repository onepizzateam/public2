"""Frozen crossed comparison. Each speaker reads both identical candidate scripts."""
import sys
from pathlib import Path
from benchmark_voice import read, verified
from retake_paper_bank import publish_json
from run_retake_paper import Moss
from score_retake_pilot import sha256
from suggest_request import suggest

LINES = ['Please keep the kitchen window open.', 'My brother bought two train tickets.']


def render(root, worker, models, ranker):
    bank = read(root/'bank.json')
    sounds, jobs, picks = {}, [], {}
    for s,clips in bank['speakers'].items():
        starter = clips['start']
        picks[s] = 'cd'[suggest(read(ranker)['weights'],starter['text'],starter['seconds'],
                                 [clips[k]['text'] for k in 'cd'])['index']]
        for k in 'cd':
            sounds[s+k]=dict(path=verified(root/clips[k]['file'],clips[k]['sha256']))
            for i,line in enumerate(LINES):
                jobs.append(((s+k,s+k),line,root/f'{s}-{k}-{i}.wav'))
    engine = Moss(worker,models,sounds)
    plan = dict(bank=sha256(root/'bank.json'),ranker=sha256(ranker),picks=picks,lines=LINES,
                engine=engine.identity,
                primary='Positive correlation of within-speaker C minus D cosine contrasts across '
                        'target 0 vs anchor and target 1 vs check. Mean of ERes, CAM, ResNet. '
                        'One-sided speaker permutation p below .05. 99999 permutations, seed 1234.',
                secondary='Predict target 1 contrast using target 0 on other speakers only. '
                          'Kernel ridge on centered ERes starter cosine Gram, lambda 1, training mean '
                          'intercept. Compare to training mean, uniform, both constants and frozen picks. '
                          'Test advantage over training mean by permuting starter identities and refitting. '
                          'No claim of population gain or comparison to stopping.')
    if (root/'lock.json').exists():
        if read(root/'lock.json')!=plan:
            raise ValueError('Protocol mismatch')
    else:
        publish_json(root/'lock.json',plan)
    for offset in range(0,len(jobs),16):
        log = root/f'batch-{offset}.json'
        batch = jobs[offset:offset+16]
        if not log.exists():
            times = engine.render_batch(batch,None)
            if len(times)!=len(batch):
                raise ValueError('Missing outputs')
            publish_json(log,[dict(file=f.name,sha=sha256(f),timing=t)
                              for (_,_,f),t in zip(batch,times)])
        print(offset+len(batch),flush=True)


if __name__=='__main__':
    render(*map(Path,sys.argv[1:]))
