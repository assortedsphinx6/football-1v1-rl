from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution

here = Path(__file__).parent
m = runpy.run_path(str(here/"measures.py"))
c1 = runpy.run_path(str(here.parent/"gate_c1_v2/run.py"))
ReceiptTest = runpy.run_path(str(here.parent/"gate_c1_v2/test_contract.py"))["ReceiptTest"]


class Fixture(unittest.TestCase):
    def test_actions(self):
        obs = np.zeros(14, np.float32)
        seed = m["noise_seed"](11, 2)
        self.assertNotEqual(seed,m["noise_seed"](11,3))
        state = torch.get_rng_state().clone()
        for sac in (False,True):
            for offset in (-.25,.6):
                mean = torch.tensor([[offset,.4]])
                log_std = torch.tensor([-.3,.1])
                d = SquashedDiagGaussianDistribution(2)
                policy = SimpleNamespace(squash_output=sac,unscale_action=lambda x:2*((x+1)/2)-1,
                    get_distribution=lambda _:d.proba_distribution(mean,log_std),
                    actor=SimpleNamespace(get_action_dist_params=lambda _:(mean,log_std,{}),action_dist=d))
                submit=policy.unscale_action if sac else lambda x: np.clip(x,-1,1)
                policy.predict=lambda *a,**kw:(submit(mean.tanh().numpy())[0],None)
                actual=m["action"](policy,obs,sac,True,11,2)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    native=submit(d.proba_distribution(mean,log_std).sample().numpy())[0]
                np.testing.assert_array_equal(native,actual)
                np.testing.assert_array_equal(actual,m["action"](policy,obs,sac,True,11,2))
                np.testing.assert_array_equal(policy.predict()[0],m["action"](policy,obs,sac,False,11,2))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_motion(self):
        def state(k,t,shot=False,ball=1.):
            return SimpleNamespace(keeper=np.array([k,0.]),ball=np.array([ball,0]),time=t,shot=shot)
        def step(a,b,streak):
            return m["interval"](a,b,np.array([1.,0.]),4.5,streak)
        a,b,c=state(0,0),state(.125,.0625),state(.125,.125)
        x=step(a,b,.25)
        self.assertEqual((x["desired"],x["realized"],x["streak"]),(4.5,2.,.3125))
        self.assertEqual(step(b,c,x["streak"])["streak"],0)
        self.assertEqual(step(c,state(.25,.1875),0)["streak"],.0625)
        self.assertEqual(step(a,state(.125,.0625,True),.25)["streak"],0)
        self.assertIsNone(step(a,a,0)["realized"])
        self.assertIsNone(step(state(1,0),state(1,.05),0)["desired"])

    def test_bootstrap(self):
        values=np.random.default_rng(7).normal(size=(8,6,2))
        result=m["analysis"](values,np.random.default_rng(3316510),37)
        rng=np.random.default_rng(3316510)
        even=rng.integers(4,size=(37,4))*2
        odd=rng.integers(4,size=(37,4))*2+1
        def primary(ids):
            return sum(np.median(values[ids,k,1])-np.median(values[ids,k,0]) for k in range(3))/3
        ci=np.percentile([primary(list(a)+list(b)) for a,b in zip(even,odd)],[2.5,97.5])
        np.testing.assert_allclose(result["ci"],ci)
        self.assertAlmostEqual(result["primary"],primary(list(range(8))))

    def test_endpoint(self):
        import hashlib, struct
        p=torch.nn.Module()
        extra=torch.tensor(1.,requires_grad=True)
        verify=runpy.run_path(str(here/"run.py"))["verified_state_hash"]
        expected=hashlib.sha256(struct.pack("=f",1.)).hexdigest()
        self.assertEqual(verify(p,[extra],expected),expected)
        with self.assertRaises(ValueError):
            verify(p,[extra],expected[::-1])


if __name__=="__main__":
    unittest.main()
