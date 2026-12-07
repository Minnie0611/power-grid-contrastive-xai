"""Numerical and methodological checks for the comparison pipeline."""
import unittest
import json

import numpy as np
import torch

from contrastive_xai import upstream_definitions
from xai_methods import (ExactNormalization, compare_maps, faithfulness, ig,
    instrumented_generator, lime, masked_signals, occlusion, positive_top, explain)


class LinearWaveform(torch.nn.Module):
    def __init__(self):
        super().__init__()
        weights=np.linspace(-1,2,40).reshape(4,10)
        self.register_buffer('weights',torch.tensor(np.repeat(weights,50,axis=1).T,dtype=torch.float32))

    def forward(self,x):
        score=(x*self.weights).sum((1,2))/50
        return torch.stack([score,torch.zeros_like(score)],dim=1)


class StudyChecks(unittest.TestCase):
    def test_exact_normalization_and_jacobian(self):
        rng=np.random.default_rng(3)
        raw=rng.normal(size=(3,500,4)).astype(np.float32)
        raw[:,:,3]=raw[:,:,3]*.05+60
        expected=upstream_definitions()['_normalize_raw'](raw)
        actual=ExactNormalization.apply(torch.from_numpy(raw)).numpy()
        np.testing.assert_array_equal(expected,actual)
        double=torch.randn(1,7,4,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(ExactNormalization.apply,(double,),eps=1e-6,atol=1e-5))
        constant=torch.ones(1,7,4,requires_grad=True)
        ExactNormalization.apply(constant).sum().backward()
        self.assertTrue(torch.equal(constant.grad,torch.ones_like(constant)))

    def test_methods_on_analytic_linear_model(self):
        torch.set_num_threads(2)
        model=LinearWaveform();x=np.ones((500,4),np.float32);reference=np.zeros_like(x)
        exact=np.linspace(-1,2,40)
        scores,diagnostic=ig(model,x,reference,0,1,16)
        np.testing.assert_allclose(scores,exact,atol=3e-6)
        self.assertLess(abs(diagnostic['completeness_residual']),1e-5)
        scores,_=occlusion(model,x,reference,0,1)
        np.testing.assert_allclose(scores,exact,atol=1e-5)
        scores,fit=lime(model,x,reference,0,1,44)
        json.dumps(fit,allow_nan=False)
        np.testing.assert_allclose(scores,exact,atol=.025)
        self.assertGreater(fit['weighted_holdout_r2'],.999)
        maps={'IG':exact,'LIME':exact.copy(),'Occlusion':exact.copy()}
        rows=faithfulness(model,x,reference,maps,0,1,4,budgets=(1,4),repeats=10)
        for method in rows:
            self.assertAlmostEqual(rows[method][1]['top_delta'],float(exact[-4:].sum()),places=5)
            self.assertEqual(len(rows[method][1]['top_units']),4)
            self.assertGreater(rows[method][1]['top_minus_random'],0)
        self.assertEqual(rows['IG'][1]['random_mean'],rows['Occlusion'][1]['random_mean'])

    def test_signed_grid_and_no_negative_fill(self):
        x=np.ones((500,4),np.float32);ref=np.zeros_like(x);masks=np.ones((1,40))
        masks[0,12]=0
        changed=masked_signals(x,ref,masks)[0]
        self.assertEqual(np.sum(changed==0),50)
        self.assertTrue(np.all(changed[100:150,1]==0))
        self.assertEqual(positive_top([-100,2,1,-3],4).tolist(),[1,2])
        self.assertEqual(compare_maps([1,2,-1],[1,2,-1])['top_jaccard'],1)

    def test_zero_noise_control_and_target_reversal(self):
        model=LinearWaveform();rng=np.random.default_rng(14)
        x=rng.normal(size=(500,4)).astype(np.float32);reference=np.zeros_like(x)
        first,_=explain(model,x,reference,0,1,100,lime_repeats=3,steps=16)
        second,_=explain(model,x+np.zeros_like(x),reference,0,1,100,lime_repeats=3,steps=16)
        for method in first:
            np.testing.assert_array_equal(first[method],second[method])
            self.assertEqual(compare_maps(first[method],second[method])['top_jaccard'],1)
        reversed_ig,_=ig(model,x,reference,1,0,16)
        np.testing.assert_allclose(reversed_ig,-first['IG'],atol=1e-6)

    def test_generator_instrumentation_preserves_rng(self):
        original=upstream_definitions()['generate_event'];instrumented=instrumented_generator()
        for cls in range(6):
            np.random.seed(22);a=original(cls);state=np.random.get_state()
            np.random.seed(22);b,meta=instrumented(cls);new_state=np.random.get_state()
            for key in a:np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(state[1],new_state[1]);self.assertEqual(state[2],new_state[2])
            self.assertEqual(meta['background'].shape,(500,4))
            if cls==5:
                for c,key in enumerate(['Va','Vb','Vc']):
                    np.testing.assert_array_equal(b[key],meta['background'][:,c])


if __name__=='__main__':unittest.main()
