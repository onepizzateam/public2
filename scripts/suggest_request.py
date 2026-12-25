"""Rank two unread English lines for an already requested retake. No synthesis."""
import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
from request_policy import features


def suggest(weights, starter, seconds, candidates):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (17,) or not np.isfinite(weights).all():
        raise ValueError("Expected the frozen 17-coefficient ranker")
    if not isfinite(seconds) or seconds <= 0 or not starter.strip():
        raise ValueError("Supply a starter transcript and its duration in seconds")
    if len(candidates)!=2 or len(set(x.strip().lower() for x in candidates if x.strip()))!=2:
        raise ValueError("Supply two different candidate lines")
    scores = [float(features(starter, seconds, (), (), t)[1:] @ weights[1:]) for t in candidates]
    chosen = int(scores[1] > scores[0])
    return dict(line=candidates[chosen], index=chosen, score_gap=abs(scores[1]-scores[0]))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('starter')
    p.add_argument('seconds',type=float)
    p.add_argument('candidates',nargs=2)
    args = p.parse_args()
    params = json.loads(args.model.read_text(encoding='utf-8'))
    print(json.dumps(suggest(params['weights'],args.starter,args.seconds,args.candidates)))
