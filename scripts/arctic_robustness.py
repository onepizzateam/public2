"""Exploratory diagnostics for the locked speaker contrasts."""
from pathlib import Path
import sys
import json
import numpy as np
from arctic_stats import transfer_matrix


def corr(a,b):
    return np.corrcoef(a,b)[0,1]


def residual(x,z):
    return x-z@np.linalg.lstsq(z,x,rcond=None)[0]


def allocation(root,r,a,b):
    from benchmark_voice import fetch, verified, read
    from score_retake_pilot import scorer
    bank=read(verified(root/'bank.json',read(root/'lock.json')['bank']))['speakers']
    embed=scorer(fetch(root.parent,'ERes'))
    starters=[bank[s]['start'] for s in r['speakers']]
    x=np.stack([embed(verified(root/v['file'],v['sha256'])) for v in starters])
    n=len(x)
    w=transfer_matrix(x@x.T)-(1-np.eye(n))/(n-1)
    # Leave-one-out predictions are compared to their own training intercept.
    # No test contrast is used to choose a threshold or a sign.
    chosen=w@a>=0
    assert np.allclose(w.diagonal(),0)
    gain=float(np.mean((chosen-chosen.mean())*b))
    base=r['policies']['fixed_d']['similarity']
    errs=np.array(r['errors'])[:,:,1]
    seconds=np.array(r['seconds'])
    from arctic_render import LINES
    def summarize(p):
        sim=base+np.mean(p*b)
        wer=np.mean(p*errs[:,0]+(1-p)*errs[:,1])/len(LINES[1].split())
        cost=np.mean(p*seconds[:,0]+(1-p)*seconds[:,1])
        return f'{sim:.4f} | {wer:.2%} | {cost:.2f}'
    return ['', '## Exploratory removal of the population average','',
            'Added after the kernel chose the same line for everyone. The residual rule uses only the '
            'sign of the individual prediction minus its training-fold mean. The comparison distributes '
            'the same expected number of C requests randomly. This isolates assignment from overall '
            'script frequency. It is a diagnostic on already inspected data.', '',
            f"C chosen for {chosen.sum()}/{n} speakers. Assignment gain {gain:+.5f}.", '',
            '| Rule | Similarity | Zipformer WER | Read seconds |','|---|---:|---:|---:|',
            f'| Residual | {summarize(chosen.astype(float))} |',
            f'| Same mix at random | {summarize(chosen.mean())} |']


def analyze(root):
    r=json.loads((root/'scores.json').read_text())
    panel=np.asarray(r['cosine_speaker_choice_target_encoder_anchor'])
    delta=panel[:,0]-panel[:,1]
    n=len(delta)
    a,b=np.array(r['line1_diff']),np.array(r['line2_diff'])
    rng=np.random.default_rng(4781)
    idx=rng.integers(0,n,size=(20000,n))
    x,y=a[idx],b[idx]
    x-=x.mean(axis=1,keepdims=True)
    y-=y.mean(axis=1,keepdims=True)
    rs=(x*y).sum(axis=1)/np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    low,high=np.nanquantile(rs,[.025,.975])
    deleted=[corr(np.delete(a,i),np.delete(b,i)) for i in range(n)]
    duration=np.asarray(r['seconds'])
    z=np.column_stack((np.ones(n),duration[:,0]-duration[:,1]))
    partial=corr(residual(a,z),residual(b,z))
    lines=['# Sensitivity to speaker, encoder and duration','',
           'These descriptive checks reuse the locked outcomes. The percentile interval resamples '
           'whole speakers with both outcomes together (20,000 draws, seed 4781). It treats the two '
           'scripts and generated targets as fixed. It does not quantify uncertainty across scripts.',
           '',f"- Primary correlation {corr(a,b):.3f}, 95% speaker bootstrap interval [{low:.3f}, {high:.3f}]",
           f"- Leave-one-speaker-out range [{min(deleted):.3f}, {max(deleted):.3f}]",
           f"- Correlation after removing linear dependence on C minus D read duration {partial:.3f}",
           '', '## Cross-encoder correlations', '',
           'Rows use target 1 and the first real anchor. Columns use target 2 and the second anchor. '
           'Each cell correlates C minus D similarity contrasts across speakers.',
           '', '| Encoder | '+' | '.join(r['encoder_order'])+' |','|---|---:|---:|---:|']
    for j,key in enumerate(r['encoder_order']):
        lines.append('| '+key+' | '+' | '.join(f'{corr(delta[:,0,j,0],delta[:,1,k,1]):.3f}' for k in range(3))+' |')
    lines+=['','## Speaker allocation versus a fixed script','',
            'The better fixed script is chosen in hindsight on target 2. The oracle also sees target 2. '
            'Their difference is the largest mean improvement any allocation could achieve on that target.',
            '',f"- Best fixed similarity {max(r['policies'][k]['similarity'] for k in ('fixed_c','fixed_d')):.4f}",
            f"- Maximum allocation improvement {(np.abs(b).mean()-abs(b.mean()))/2:.4f}",
            f"- Target 2 speakers favoring C {int((b>0).sum())}/{n}",
            '', 'Even a repeatable contrast may come from a better individual take. Separating take quality '
            'from script suitability requires independent recordings of the same lines by the same people.']
    lines+=allocation(root,r,a,b)
    (root/'robustness.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
