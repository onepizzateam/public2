"""Pre-recording acquisition. Only the starter, its probes and unread text enter."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import re

import cmudict
import jiwer
import numpy as np

from run_retake_paper import acquisition
from score_retake_pilot import words

VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
RESONANT = VOWELS | set("L M N NG R W Y".split())
GROUPS = [VOWELS, RESONANT - VOWELS, set("P T K B D G".split()),
          set("S Z SH ZH F V TH DH HH CH JH".split())]


@lru_cache(maxsize=1)
def lexicon():
    return cmudict.dict()


@lru_cache(maxsize=8192)
def phones(text):
    sequence = []
    for word in words(text).split():
        pronunciations = lexicon().get(word)
        if pronunciations:
            sequence.extend(re.sub(r'\d', '', token) for token in pronunciations[0])
        else:
            sequence.append('?' + word)
    return tuple(sequence)


def inventory(tokens):
    return Counter(p for p in tokens if not p.startswith('?'))


def error_counts(prompts, probes):
    # Align phone sequences so two spellings of the same sound incur zero cost.
    deficit = Counter()
    for text, row in zip(prompts, probes, strict=True):
        reference = phones(text)
        predicted = phones(row['transcript'])
        alignment = jiwer.process_words(' '.join(reference), ' '.join(predicted))
        for span in alignment.alignments[0]:
            if span.type in ('delete', 'substitute'):
                deficit.update(inventory(reference[span.ref_start_idx:span.ref_end_idx]))
    return deficit


def features(starter, seconds, prompts, probes, candidate):
    known = inventory(phones(starter))
    tokens = phones(candidate)
    counts = inventory(tokens)
    n = max(1, counts.total())
    gaps = error_counts(prompts, probes)
    # Predict voicing time from the starter's phone rate. Saturate repeated units.
    duration = n * seconds / max(1, known.total())
    budget = max(4., duration)
    repair = sum(min(counts[p], 2) * gaps[p] / (1 + known[p]) for p in counts) / budget
    gain = sum(np.log1p(counts[p] / (1 + known[p])) * (2 if p in RESONANT else 1)
               for p in counts) / budget
    balance = [sum(counts[p] for p in group) / n for group in GROUPS]
    shifts = [abs(frac - sum(known[p] for p in group) / max(known.total(), 1))
              for frac, group in zip(balance, GROUPS)]
    # Sharing a voiced context may stabilize identity, even when novel coverage is low.
    shared = sum(min(known[p], counts[p]) for p in RESONANT) / n
    stress_proxy = len(set(tokens) & VOWELS)
    return np.array([repair, gain, duration, abs(duration - 5), shared, stress_proxy,
                     len(set(zip(tokens, tokens[1:]))) / n, len(counts), len(tokens)-counts.total(),
                     *balance, *shifts], dtype=float)


def fit(examples, alpha=16.):
    # Group weights give each speaker equal total influence, regardless of pair count.
    x, y, w = [], [], []
    for examples_for_speaker in examples.values():
        for vectors, truth in examples_for_speaker:
            pairs = list(combinations(sorted(vectors), 2))
            for i, j in pairs:
                x.append(vectors[i] - vectors[j])
                y.append(truth[i] - truth[j])
                w.append(1. / (len(pairs) * len(examples_for_speaker)))
    x, w = np.array(x), np.array(w)
    scale = np.sqrt(np.average(x*x, weights=w, axis=0) + 1e-6)
    z = x / scale
    coef = np.linalg.solve((z.T * w) @ z + alpha * np.eye(z.shape[1]), (z.T * w) @ y)
    return coef / scale


def decide(starter, seconds, prompts, probes, candidates, weights):
    if set(candidates) != {'c', 'd'} or not all(isinstance(v, str) for v in candidates.values()):
        raise ValueError('Expected two unread texts')
    vectors = {k: features(starter, seconds, prompts, probes, candidates[k]) for k in 'cd'}
    coverage, old = acquisition(candidates, starter, probes, prompts)
    scores = {
        'phone_coverage': {k: len(set(phones(v)) - set(phones(starter))) for k,v in candidates.items()},
        'repair': {k: float(v[0]) for k,v in vectors.items()},
        'voiced_gain': {k: float(v[1]) for k,v in vectors.items()},
        'paired': {k: float(v @ weights) for k,v in vectors.items()}
    }
    choices = dict(keep='a', fixed='c', coverage=coverage, original=old)
    for method, values in scores.items():
        choices[method] = max('cd', key=lambda k: (values[k], k == coverage))
    return choices, scores
