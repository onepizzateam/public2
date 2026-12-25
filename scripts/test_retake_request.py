"""Regression tests for pre-capture acquisition, inference and costs."""
import unittest
import numpy as np

from request_policy import decide, error_counts, fit
from request_active import profile
from request_report import sign_flip, secondary_summary, summarize
from request_limits import limits
from suggest_request import suggest
from request_backup import retry


class RequestTests(unittest.TestCase):
    def test_fast_skips_probe_weight(self):
        weights = np.zeros(17)
        weights[0] = 9999
        args = ('I will be home soon.',4.7,['Red jacket here.', 'The garden is full of flowers.'])
        self.assertEqual(suggest(weights,*args)['score_gap'],0.)
        with self.assertRaises(ValueError):
            suggest(weights,args[0],-1,args[2])

    def test_backup_selection_excludes_scoring_recognizer(self):
        row = dict(errors=1,words=2,zip_errors=0,eres=.2)
        backup = dict(row,zip_errors=2)
        a = [('go now','go',row)]
        b = [('go now','go now',backup)]
        self.assertEqual(retry(a,b)['zip_wer'],1.)
        self.assertEqual(retry(a,a)['ask'],0.)

    def test_homophones_and_deletions(self):
        self.assertFalse(error_counts(['The ferry leaves'],[{'transcript':'the fairy leaves'}]))
        gaps = error_counts(['The ferry leaves'],[{'transcript':'the ferry'}])
        self.assertGreater(gaps.total(),0)

    def test_unread_candidates_and_preference(self):
        probes = [dict(transcript='the',words=2,errors=1)]
        candidates = dict(c='red',d='blue')
        out, scores = decide('I am here',4.5,['the blue'],probes,candidates,np.zeros(17))
        self.assertEqual(out['repair'],'d')
        with self.assertRaises(ValueError):
            decide('I am here',4.5,['the blue'],probes,dict(c={},d='blue'),np.zeros(17))

    def test_fit_is_invariant_to_common_voice_offset(self):
        x = dict(a=np.array([1.,2.]),b=np.array([3.,1.]))
        def learn(offset):
            return fit({'s':[(x,dict(a=.1+offset,b=.3+offset))]})
        np.testing.assert_allclose(learn(.25),learn(0))
        self.assertGreater((x['b']-x['a']) @ learn(0),0)

    def test_profile_rejects_silence(self):
        with self.assertRaises(ValueError):
            profile(np.zeros(16000),'test')

    def test_small_panel_inference(self):
        self.assertEqual(sign_flip([0]*8),1.)
        self.assertEqual(sign_flip([1]*8),2/256)
        self.assertEqual(sign_flip([1,-1]),1.)

    def test_budget_and_oracle(self):
        cells = {k:dict(sim=float(i),seconds=0 if k=='a' else 4)
                 for i,k in enumerate('acd')}
        decisions = {s:dict(choices=dict(paired='d',keep='a')) for s in ('1','2')}
        scores = {s:cells for s in decisions}
        aggregate, contrasts = summarize(decisions,scores)
        self.assertEqual(aggregate['uniform']['sim'],1.5)
        self.assertEqual(contrasts['uniform']['delta'],.5)
        active = {s:dict(ask=s=='1',acoustic='c',pooled='c',active='c' if s=='1' else 'a')
                  for s in decisions}
        extra = secondary_summary(active,scores)
        for name in ('active','same_gate_uniform','same_budget_random'):
            self.assertEqual(extra[name]['seconds'],2)
        decisions['1']['choices']['paired'] = 'a'
        with self.assertRaises(ValueError):
            summarize(decisions,scores)

    def test_oracle_obeys_error_limit(self):
        cells = dict(c=dict(sim=.5,wer=.1,zip_wer=.2),d=dict(sim=.3,wer=.0,zip_wer=.3))
        out = limits({'x':cells,'y':cells},dict(wer=.05,zip_wer=.25))
        self.assertEqual(out['assignments'],4)
        self.assertEqual(out['eligible_both'],2)
        self.assertAlmostEqual(out['best_both'],.4)
        self.assertEqual(out['best_unrestricted'],.5)
