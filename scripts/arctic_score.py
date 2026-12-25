"""Score the frozen shared-text experiment. Keep embeddings and recordings local."""
import sys
import time
from pathlib import Path
import numpy as np
from arctic_bank import SPEAKERS
from arctic_render import LINES
from arctic_stats import evaluate
from benchmark_voice import fetch, verified, read
from benchmark_completion import independent_metrics
from check_replacement_asr import recognizer, transcribe
from retake_paper_bank import publish_json
from score_retake_pilot import scorer, sha256


def score(root,cache,wait):
    plan = read(root/'lock.json')
    bank = read(verified(root/'bank.json',plan['bank']))['speakers']
    if list(bank)!=SPEAKERS or list(plan['lines'])!=LINES:
        raise ValueError('Unexpected bank')
    enc = {k:scorer(fetch(cache,k)) for k in ('ERes','CAM','ResNet')}
    asr = recognizer(cache/'zipformer-small.tar.bz2')
    shape = (len(SPEAKERS),2,2)
    data = np.zeros(shape+(3,2))
    errors = np.zeros(shape)
    duration = np.zeros(shape[:2])
    starters = []
    for i,s in enumerate(SPEAKERS):
        def source(k):
            row = bank[s][k]
            return verified(root/row['file'],row['sha256'])
        starters.append(enc['ERes'](source('start')))
        references = {name:np.stack([fn(source(k)) for k in ('anchor','check')]) for name,fn in enc.items()}
        log = root/f'batch-{16*(i//4)}.json'
        while wait and not log.exists():
            time.sleep(4)
        hashes = {row['file']:row['sha'] for row in read(log)}
        for j,k in enumerate('cd'):
            source(k)
            duration[i,j] = bank[s][k]['seconds']
            for l,line in enumerate(LINES):
                name = f'{s}-{k}-{l}.wav'
                wav = verified(root/name,hashes[name])
                for m,(key,fn) in enumerate(enc.items()):
                    data[i,j,l,m] = references[key] @ fn(wav)
                errors[i,j,l] = independent_metrics(line,transcribe(asr,wav))['errors']
        print('Scored',s,flush=True)
    if not np.isfinite(data).all():
        raise ValueError('Invalid scores')
    vectors = np.stack(starters)
    a,b = data[:,:,0,:,0].mean(axis=2), data[:,:,1,:,1].mean(axis=2)
    results = evaluate(a,b,vectors@vectors.T,[plan['picks'][s]=='c' for s in SPEAKERS])
    results.update(speakers=SPEAKERS, lock_sha=sha256(root/'lock.json'),encoder_order=list(enc),
                   cosine_speaker_choice_target_encoder_anchor=data.tolist(),
                   errors=errors.tolist(),seconds=duration.tolist())
    for name,row in results['policies'].items():
        p = np.asarray(dict(fixed_c=1.,fixed_d=0.,uniform=.5,frozen=[plan['picks'][s]=='c' for s in SPEAKERS],
                             training_mean=results['mean_c'],kernel=results['kernel_c'],
                             diagnostic_oracle=a[:,0]>=a[:,1])[name],dtype=float)
        row['wer'] = float(np.mean(p*errors[:,0,1]+(1-p)*errors[:,1,1])/len(LINES[1].split()))
        row['seconds'] = float(np.mean(p*duration[:,0]+(1-p)*duration[:,1]))
    publish_json(root/'scores.json',results)
    write_report(root,results)


def write_report(root,r):
    lines = ['# Does the preferred read persist across targets?', '',
             'Each of 18 CMU Arctic speakers supplies the same five scripts. The two candidate reads '
             'condition two MOSS outputs each. We compare the first output against one real anchor and '
             'the second against another. Candidate advantage means mean cosine for C minus D across '
             'ERes2Net, CAM++ and ResNet34. Speaker is the unit of analysis.', '',
             f"Contrast correlation **{r['correlation']:.3f}** (one-sided permutation p = {r['p']:.5f}). "
             f"The better read agreed across both target and anchor changes for {r['match_count']}/18 speakers.",
             '', '| Policy | C selections | Second-target similarity | Zipformer WER | Read seconds |',
             '|---|---:|---:|---:|---:|']
    for name, row in r['policies'].items():
        lines.append(f"| {name} | {row['c_count']:g} | {row['similarity']:.4f} | {row['wer']:.2%} | {row['seconds']:.2f} |")
    lines += ['',f"The starter kernel changed {r['switches']}/18 choices relative to the training mean. "
              f"Mean gain {r['kernel_delta']:+.5f} (secondary one-sided permutation p = {r['kernel_p']:.5f}).",
              '', 'The training mean and kernel use target 1 labels from the other 17 speakers only. '
              'The kernel regresses the signed candidate advantage on starter ERes2Net cosine with '
              'unit ridge penalty and a training-fold intercept. The diagnostic oracle uses the same '
              'speaker’s target 1 contrast. It needs both recordings and cannot select an unread line. '
              'Uniform is an exact expectation. WER and duration are exploratory.', '',
              'Both tests use 99,999 permutations and seed 1234. The primary shuffles second-target '
              'contrasts across speakers. The secondary shuffles starter identity relative to paired '
              'outcomes and recomputes all folds. They assume speaker exchangeability. The same two '
              'candidate recordings recur across targets. Stable effects can reflect individual take '
              'quality, duration or recording conditions. This design cannot separate those from '
              'speaker-by-text interactions. The corpus, candidate pair and synthesizer are fixed.']
    (root/'scores.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    score(Path(sys.argv[1]),Path(sys.argv[2]),'--wait' in sys.argv)
