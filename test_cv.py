import csv
import unittest
import torch
from cv_trial import SharedBank, make
from model_c import Retina


class CVTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_per_color(self):
        x=torch.rand(3,3,32,32)
        for arm in ('fixed','multi'):
            front=SharedBank(arm)
            y=front(x)
            self.assertEqual(y.shape,(3,6,32,32))
            for c in range(3):
                ref=sum(f(x[:,c:c+1]) for f in front.filters)/len(front.filters)
                torch.testing.assert_close(ref,y[:,[c,c+3]],atol=1e-6,rtol=1e-5)

    def test_initialization(self):
        x=torch.rand(4,3,32,32)
        fixed,learn=make('multi_fixed',True),make('multi',True)
        self.assertTrue(torch.equal(fixed(x)[0],learn(x)[0]))
        learn(x)[0].square().sum().backward()
        for f in learn.front.filters:
            self.assertTrue(torch.isfinite(f.raw.grad).all() and f.raw.grad.abs().min()>0)
        self.assertTrue(all(not f.raw.requires_grad for f in fixed.front.filters))

    def test_grid(self):
        for name in ('fashion-grid.csv','fashion-grid-rms.csv'):
            with open(name) as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),25)
            self.assertEqual(len({(r['center'],r['surround']) for r in rows[1:]}),24)
            self.assertTrue(all(float(r['center'])<float(r['surround']) for r in rows))
            self.assertTrue(all(0<=float(r[k])<=1 for r in rows for k in ('clean','blur_16','noise_16','dark_40')))
