from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import sys
import unittest

import numpy as np
import torch
from gymnasium.spaces import Box
sys.path.insert(0,str(Path(__file__).resolve().parent))
from trace_d1 import INSERT,BATCH,WitnessReplay,pack_batch
from analysis_d1 import early
from run import state_bytes, learner_digest, json_new


class Fixture(unittest.TestCase):
    def test_replay_and_objectives(self):
        with TemporaryDirectory() as tmp:
            b=WitnessReplay(100,Box(-1,1,(14,),np.float32),Box(-1,1,(2,),np.float32),
                            folder=tmp,device="cpu")
            obs=np.zeros((1,14),np.float32)
            action=np.ones((1,2),np.float32)
            for i in range(3):
                nxt=obs.copy()
                nxt[0,0]=i+1
                b.add(obs,nxt,action,np.array([i]),np.array([i==1]),
                      [dict(scenario_id=10+i,outcome="save" if i==1 else "ongoing",
                            submitted=action[0],terminal_observation=nxt[0])])
            records=np.fromfile(Path(tmp)/"insertions.bin",dtype=INSERT)
            slots=np.array([1,2,1])
            data=b._get_samples(slots)
            t=torch.ones((3,1))
            a=torch.ones((3,2))
            soft=2+.5
            local=dict(replay_data=data,actions_pi=a,next_actions=-a,log_prob=-t,next_log_prob=-t,
                       target_q_values=data.rewards+(1-data.dones)*.99*soft,min_qf_pi=t,
                       ent_coef=torch.tensor(.5),current_q_values=(t,2*t),discounts=.99)
            def pack(s):
                return pack_batch(records,s,np.zeros(3,int),3,local,(a,-a),(2*t,3*t))
            rows=pack(slots)
            self.assertEqual(rows.dtype,BATCH)
            np.testing.assert_array_equal(rows["slot"],slots)
            np.testing.assert_array_equal(rows["age"],[1,0,1])
            np.testing.assert_array_equal(rows["done"],[1,0,1])
            np.testing.assert_allclose(rows["y"],[1,2+.99*2.5,1])
            np.testing.assert_allclose(rows["alpha_log_pi"],-.5)
            np.testing.assert_allclose(rows["td2"],2-rows["y"])
            with self.assertRaises(AssertionError):
                pack(np.array([2,1,2]))
            with self.assertRaises(ValueError):
                pack(np.array([3,2,1]))

    def test_snapshot_and_isolation_witness(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            a=np.zeros((2,1),np.float32)
            replay=SimpleNamespace(pos=1,buffer_size=2,full=False,folder=folder,**{n:a.copy() for n in
                ("observations","actions","next_observations","rewards","dones","timeouts")})
            (folder/"insertions.bin").write_bytes(b"mock insertion")
            policy=torch.nn.Linear(2,1)
            opt=SimpleNamespace(state_dict=lambda:{"state":{},"param_groups":[]})
            net=SimpleNamespace(optimizer=opt)
            space=SimpleNamespace(_np_random=np.random.default_rng(1))
            model=SimpleNamespace(policy=policy,log_ent_coef=torch.tensor(0.,requires_grad=True),
                actor=net,critic=net,ent_coef_optimizer=opt,get_env=lambda:SimpleNamespace(_seeds=[1]),
                action_space=space,_last_obs=a,_last_episode_starts=[False],num_timesteps=1,
                _n_updates=0,replay_buffer=replay)
            env=SimpleNamespace(_np_random=None,stream=np.random.default_rng(2),draws=1,state=None,
                                fixed_opponent="direct")
            def digest():
                return hashlib.sha256(state_bytes(model,env)).hexdigest()
            first=digest()
            self.assertEqual(first,digest())
            replay.rewards[0,0]=1
            self.assertNotEqual(first,digest())
            replay.rewards[0,0]=0
            env.stream.random()
            self.assertNotEqual(first,digest())
            self.assertEqual(len(learner_digest(policy,[model.log_ent_coef])),64)
            self.assertIsNone(model.log_ent_coef.grad)
            json_new(folder/"meta",{})
            with self.assertRaises(FileExistsError):
                json_new(folder/"meta",{})

    def test_auc(self):
        self.assertEqual(early([40,20,28,80,90]),(27.,20.))


if __name__=="__main__":
    unittest.main()
