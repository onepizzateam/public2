"""Speaker-level randomization tests for two matched acquisition choices."""
import numpy as np


def transfer_matrix(gram):
    """Map training contrasts to predictions. No row uses its own response."""
    n = len(gram)
    weights = np.zeros((n,n))
    center = np.eye(n-1) - 1/(n-1)
    for i in range(n):
        mask = np.arange(n)!=i
        train = gram[np.ix_(mask,mask)]
        cross = (gram[i,mask]-train.mean(axis=0))@center
        weights[i,mask] = 1/(n-1)+np.linalg.solve(center@train@center+np.eye(n-1),cross)@center
    return weights


def evaluate(a,b,gram,old,draws=99999):
    # Inputs are speakers by [C,D]. A and B use disjoint targets and anchors.
    n = len(a)
    if a.shape!=(n,2) or b.shape!=a.shape or gram.shape!=(n,n) or n<3:
        raise ValueError('Incomplete panel')
    x,y = a[:,0]-a[:,1],b[:,0]-b[:,1]
    if min(x.std(),y.std()) < 1e-12:
        raise ValueError('No variation for correlation')
    corr = float(np.corrcoef(x,y)[0,1])
    W = transfer_matrix(gram)
    base = (x.sum()-x)/(n-1)
    pred = W@x
    effect = float(np.mean(((pred>=0).astype(float)-(base>=0))*y))
    extreme = benefit = 0
    rng = np.random.default_rng(1234)
    # Reassign the joint pair of labels to the fixed starter kernels. The
    # leave-one-out operator depends only on kernels, so one multiply refits all folds.
    for offset in range(0,draws,1000):
        perm = rng.random((min(1000,draws-offset),n)).argsort(axis=1)
        r = ((y[perm]-y.mean())@(x-x.mean()))/(n*x.std()*y.std())
        extreme += int((r>=corr-1e-12).sum())
        decisions = (x[perm]@W.T >= 0).astype(float)
        gains = ((decisions-(base[perm]>=0))*y[perm]).mean(axis=1)
        benefit += int((gains>=effect-1e-12).sum())
    policies = dict(fixed_c=np.ones(n),fixed_d=np.zeros(n),uniform=np.full(n,.5),
                    frozen=np.asarray(old),training_mean=base>=0,kernel=pred>=0,
                    diagnostic_oracle=x>=0)
    return dict(correlation=corr,p=(1+extreme)/(draws+1),draws=draws,
                kernel_delta=effect,kernel_p=(1+benefit)/(draws+1),
                switches=int(((pred>=0)!=(base>=0)).sum()),
                policies={k:dict(c_count=float(v.sum()),similarity=float(np.mean(b[:,1]+v*y)))
                          for k,v in policies.items()},
                match_count=int(((x>=0)==(y>=0)).sum()),
                line1_diff=x.tolist(),line2_diff=y.tolist(),
                kernel_c=(pred>=0).tolist(),mean_c=(base>=0).tolist())
