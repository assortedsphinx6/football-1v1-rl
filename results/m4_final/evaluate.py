"""One-time D1 deployment. Default invocation prints usage."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3 import PPO,SAC
from football_rl import offline_collect, offline_learning, training, official
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv
from football_rl.evaluation import rollout
from football_rl.offline_data import ROOT,config,file_hash,write_json
from football_rl.offline_learning import Learner
from football_rl.opponents import BANKS

FIT=ROOT/"results/m4_fits"
OUT=ROOT/"artifacts/m4-mixed-paired-v1/final-01"
SET="42b7dbb8e21aba94678a62b99d136b6de0ce93050f2432cf353d8839fdb663d3"
M3="1500a863a3db60d7b9bc6ca73514ff56e5b8c115d7e2170dade9c3397d844055"
NAMES=[f"{m}-s{s}" for m in ("bc","iql") for s in range(3)]
BANK={"final_id":range(920000000,920001000),"held_out":range(930000000,930000500)}
FIELDS="policy scenario_id opponent_id steps outcome base_reward shot time bank event_fraction ball_x ball_y keeper_distance terminated truncated".split()
def inputs(digest):
    path=FIT/"set.json"
    if digest!=SET or file_hash(path)!=SET:raise ValueError("complete-set authentication")
    data=json.loads(path.read_text())
    assert set(data["runs"])==set(NAMES)
    hashes={}
    def check(p,h):
        assert file_hash(p)==h,p
        hashes[str(p.relative_to(ROOT))]=h
    check(path,SET)
    for n,h in data["evidence"].items():check(FIT/n,h)
    for name,items in data["runs"].items():
        for n,item in items.items():check(FIT/name/n,item["sha256"])
        check(ROOT/"artifacts/m4-mixed-paired-v1/official-fits-01"/name/"checkpoint.pt",items["checkpoint.pt"]["sha256"])
    for n,h in [("m4_offline",data["config_sha256"]),("m3_official","ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644")]:check(ROOT/f"configs/{n}.json",h)
    for item in json.loads((ROOT/"results/m4_dataset/files.json").read_text()):
        n=item["name"]
        check(ROOT/"results/m4_dataset"/n,item["sha256"])
        if n!="witness.json":check(ROOT/"artifacts/m4-mixed-paired-v1/dataset-01"/n,item["sha256"])
    check(ROOT/"results/m4_dataset/manifest.json",data["manifest_sha256"])
    raw=ROOT/"artifacts/m3-official-v1/final-01"
    check(raw/"episodes.csv",M3)
    assert hashlib.sha256(gzip.decompress((ROOT/"results/m3_final/episodes.csv.gz").read_bytes())).hexdigest()==M3
    assert (raw/"evaluation.json").read_bytes()==(ROOT/"results/m3_final/evaluation.json").read_bytes()
    assert json.loads((raw/"evaluation.json").read_text())["ledger_sha256"]==M3
    assert all(BANKS[k]==v for k,v in BANK.items())
    return hashes

def policy(name):
    method,seed=name.split("-s")
    learner=Learner(method,int(seed),config()["learning"])
    ck=torch.load(FIT/name/"checkpoint.pt",weights_only=True,map_location="cpu")
    assert (ck["method"],ck["seed"])==(method,int(seed))
    learner.load_state_dict(ck["state"])
    learner.eval()
    @torch.inference_mode()
    def act(obs):
        assert obs.shape==(14,) and obs.dtype==np.float32
        a=learner.actor(torch.from_numpy(obs)).numpy()
        assert a.shape==(2,) and a.dtype==np.float32 and np.isfinite(a).all() and (abs(a)<=1).all()
        return a
    return act

def evaluate(digest):
    before=inputs(digest)
    OUT.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    pitch=PitchConfig(**json.loads((ROOT/"configs/m3_official.json").read_text())["pitch"])
    counts=Counter();calls={};witness=hashlib.sha256()
    reset,step=FootballEnv.reset,FootballEnv.step
    active=False
    def observed_reset(env,*,options):
        nonlocal active,nsteps
        assert not active and env.bank==bank and options=={"scenario_id":sid} and sid in BANK[bank]
        assert counts[name,bank,"resets"]<len(BANK[bank])
        active=True;nsteps=0;counts[name,bank,"resets"]+=1
        return reset(env,options=options)
    def observed_step(env,a):
        nonlocal active,nsteps,flags
        assert active
        obs,r,t,h,info=step(env,a)
        counts[name,bank,"steps"]+=1;nsteps+=1
        if t or h:
            active=False;flags=dict(terminated=t,truncated=h)
            assert r==info["base_reward"] and info["steps"]==nsteps and info["scenario_id"]==sid
            witness.update(json.dumps([name,sid,nsteps,r,bool(t),bool(h),info["outcome"]]).encode())
        return obs,r,t,h,info
    start=perf_counter()
    with ExitStack() as stack,(OUT/"episodes.csv").open("x",newline="") as f:
        def trap(obj,attr):
            key=obj.__name__+"."+attr;calls[key]=0
            def blocked(*a,**kw):
                calls[key]+=1
                raise RuntimeError(key)
            stack.enter_context(patch.object(obj,attr,blocked))
        for obj in [torch.optim.Optimizer,*torch.optim.Optimizer.__subclasses__()]:
            if hasattr(obj,"step"):trap(obj,"step")
        for obj,attr in [(Learner,"update"),(PPO,"learn"),(SAC,"learn"),(PPO,"train"),(SAC,"train"),(training,"train_run"),(offline_learning,"fit"),(offline_collect,"collect"),(official,"final_evaluation")]:trap(obj,attr)
        stack.enter_context(patch.object(FootballEnv,"reset",observed_reset))
        stack.enter_context(patch.object(FootballEnv,"step",observed_step))
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
        for name in NAMES:
            act=policy(name)
            for bank,ids in BANK.items():
                env=FootballEnv(pitch,bank=bank)
                for sid in ids:
                    flags={};nsteps=0
                    row=rollout(env,act,sid).info
                    assert not active and flags and row["bank"]==bank
                    writer.writerow(dict(policy=name,**row,**flags));f.flush()
                env.close()
    seconds=perf_counter()-start
    assert not any(calls.values()) and inputs(digest)==before
    write_json(OUT/"evaluation.json",dict(inputs=before,ledger_sha256=file_hash(OUT/"episodes.csv"),seconds=seconds,
        interaction_counts={"/".join(k):v for k,v in counts.items()},terminal_witness=witness.hexdigest(),forbidden_calls=calls,
        command=sys.argv,python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform(),threads=torch.get_num_threads(),
        environment={k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","MPLCONFIGDIR")},
        source={str(p.relative_to(ROOT)):file_hash(p) for p in [Path(__file__).resolve(),*sorted((ROOT/"src/football_rl").glob("*.py"))]}))

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--authorize-final",action="store_true");parser.add_argument("--set-sha256")
    a=parser.parse_args(argv)
    if a.authorize_final:evaluate(a.set_sha256)
    else:parser.print_help()
if __name__=="__main__":main()
