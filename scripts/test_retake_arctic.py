"""Check exact refits, speaker isolation and invariance to candidate relabeling."""
import unittest
import numpy as np
from arctic_stats import evaluate, transfer_matrix


class CrossedTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(91)
        self.x=rng.normal(size=(18,6))
        self.x/=np.linalg.norm(self.x,axis=1,keepdims=True)
        self.gram=self.x@self.x.T
        self.a,self.b=rng.random((2,18,2))

    def test_closed_form_matches_direct_ridge(self):
        W=transfer_matrix(self.gram)
        np.testing.assert_allclose(W.sum(axis=1),1)
        np.testing.assert_array_equal(W.diagonal(),0)
        y=self.a[:,0]-self.a[:,1]
        for i in range(len(y)):
            mask=np.arange(len(y))!=i
            center=self.x[mask].mean(axis=0)
            X=self.x[mask]-center
            beta=np.linalg.solve(X.T@X+np.eye(X.shape[1]), X.T@(y[mask]-y[mask].mean()))
            self.assertAlmostEqual(W[i]@y, y[mask].mean()+(self.x[i]-center)@beta)

    def test_label_symmetry(self):
        a=evaluate(self.a,self.b,self.gram,[True]*18,999)
        b=evaluate(self.a[:,::-1],self.b[:,::-1],self.gram,[False]*18,999)
        for k in ('correlation','p','kernel_delta','kernel_p'):
            self.assertAlmostEqual(a[k],b[k])
        self.assertAlmostEqual(a['policies']['kernel']['similarity'],b['policies']['kernel']['similarity'])

    def test_identical_starters_no_gain(self):
        a=evaluate(self.a,self.b,np.ones((18,18)),[True]*18,999)
        self.assertEqual(a['switches'],0)
        self.assertEqual(a['kernel_p'],1.)

    def test_repeatable_signal(self):
        a=evaluate(self.a,self.a,self.gram,[True]*18,999)
        self.assertAlmostEqual(a['correlation'],1)
        self.assertEqual(a['p'],.001)
        with self.assertRaises(ValueError):
            evaluate(self.a,np.zeros_like(self.a),self.gram,[True]*18,999)
