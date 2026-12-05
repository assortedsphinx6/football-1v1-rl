"""Research-only paired SAC temperature driver. Empirical use requires a separate release."""
import argparse
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import runpy
import signal
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/"src")]
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np
import torch
from stable_baselines3.sac.policies import SACPolicy
from football_rl.env import FootballEnv
from football_rl.config import PitchConfig
from trace_d1 import WitnessReplay, ObservedSAC, require, sha_file, array

VERIFY=runpy.run_path(str(HERE.parent/"gate_c1_v2/run.py"))["verified_state_hash"]
CONFIG=ROOT/"configs/m3_official.json"
ART=ROOT/"artifacts/d1-temperature-v1"
STEPS=(0,10240,20480,30720,40960)


def checked_sources():
    from importlib.metadata import version
    from importlib.util import find_spec
    reg=json.loads((HERE/"registration.json").read_text())
    for key,h in reg["sha256"].items():
        require(sha_file(HERE/key)==h,key)
    pins=json.loads((HERE/"runtime.json").read_text())
    for package,v in pins["versions"].items():
        require(version(package)==v,package)
    require(sys.version_info[:3]==(3,11,4),"Python")
    for mod,h in pins["modules"].items():
        require(sha_file(find_spec(mod).origin)==h,mod)


def json_new(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)
        f.write("\n")


def learner_digest(policy,extra):
    h=hashlib.sha256()
    for t in [*policy.state_dict().values(),*extra]:
        h.update(array(t).tobytes())
    return VERIFY(policy,extra,h.hexdigest())


class ResearchEnv(FootballEnv):
    def __init__(self,pitch,stream):
        super().__init__(pitch)
        self.stream=np.random.default_rng(stream)
        self.draws=0

    def reset(self,**kwargs):
        sid=int(self.stream.integers(960000000,970000000))
        self.draws+=1
        self.fixed_opponent=("direct","dribbling")[sid%2]
        return super().reset(seed=sid,options={"scenario_id":sid})

    def step(self,action):
        obs,reward,done,trunc,info=super().step(action)
        info["submitted"]=np.asarray(action).copy()
        return obs,reward,done,trunc,info


def rng_of(space):
    rng=space._np_random
    return None if rng is None else rng.bit_generator.state


def state_bytes(model,env):
    b=model.replay_buffer
    require(not b.full and b.pos==model.num_timesteps,"replay cursor")
    replay={}
    for name in ("observations","actions","next_observations","rewards","dones","timeouts"):
        replay[name]=hashlib.sha256(getattr(b,name)[:b.pos].tobytes()).hexdigest()
    vec=model.get_env()
    payload=dict(policy=model.policy.state_dict(),temperature=model.log_ent_coef.detach(),
                 optimizers=[o.state_dict() for o in (model.actor.optimizer,model.critic.optimizer,
                                                      model.ent_coef_optimizer)],
                 replay=dict(pos=b.pos,full=b.full,capacity=b.buffer_size,live=replay,
                             insertions_sha256=sha_file(b.folder/"insertions.bin") if b.pos else None),
                 rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                          stream=env.stream.bit_generator.state,action=rng_of(model.action_space),env=rng_of(env)),
                 episode=dict(draws=env.draws,state=env.state,scenario=getattr(env,"scenario",None),
                              steering=getattr(env,"steering",None),sid=getattr(env,"scenario_id",None),
                              opponent=env.fixed_opponent,vec_seeds=vec._seeds,last_obs=model._last_obs,
                              episode_starts=model._last_episode_starts),
                 num_timesteps=model.num_timesteps,updates=model._n_updates,
                 config_sha256=sha_file(CONFIG),registration_sha256=sha_file(HERE/"registration.json"))
    out=io.BytesIO()
    torch.save(payload,out)
    return out.getvalue()


def evaluate(path,expected,bank):
    require(sha_file(path)==expected and bank in ("diagnostic","fresh"),"snapshot identity/bank")
    data=torch.load(path,map_location="cpu",weights_only=False)
    cfg=json.loads(CONFIG.read_text())
    pitch=PitchConfig(**cfg["pitch"])
    base=950020000 if bank=="diagnostic" else 950021000
    envs=[FootballEnv(pitch,opponent=k) for k in ("direct","dribbling")]
    policy=SACPolicy(envs[0].observation_space,envs[0].action_space,lambda _:0.,
                     **cfg["sac"]["policy_kwargs"])
    policy.load_state_dict(data["policy"],strict=True)
    policy.set_training_mode(False)
    meta=json.loads(path.with_suffix(".json").read_text())
    VERIFY(policy,[data["temperature"]],meta["learner_sha256"])
    rows=[]
    with torch.inference_mode():
        probe=policy.predict(np.zeros(14,np.float32),deterministic=True)[0]
        require(probe.tobytes().hex()==meta["probe"],"snapshot action parity")
        for sid in range(base,base+100):
            env=envs[sid%2]
            obs,info=env.reset(seed=sid,options={"scenario_id":sid})
            require(info["scenario_id"]==sid,"evaluation binding")
            for step in range(1,161):
                obs,_,term,trunc,info=env.step(policy.predict(obs,deterministic=True)[0])
                require(not trunc,"evaluation truncation")
                if term:
                    rows.append([sid,step,info["outcome"]])
                    break
            else:
                raise ValueError("evaluation horizon")
    VERIFY(policy,[data["temperature"]],meta["learner_sha256"])
    json_new(path.with_suffix("."+bank+".json"),rows)


def cell(cfg,seed,stream,arm):
    folder=ART/f"{seed}-{arm}"
    folder.mkdir()
    env=ResearchEnv(PitchConfig(**cfg["pitch"]),stream)
    recipe=deepcopy(cfg["sac"])
    recipe["ent_coef"]=arm
    model=ObservedSAC("MlpPolicy",env,seed=seed,device="cpu",replay_buffer_class=WitnessReplay,
                      replay_buffer_kwargs=dict(folder=folder),**recipe)
    model.get_env().seed(stream)
    require(model.target_entropy==-2 and all(not o.state for o in
            (model.actor.optimizer,model.critic.optimizer,model.ent_coef_optimizer)),"initial optimizer state")
    np.testing.assert_allclose(model.log_ent_coef.exp().item(),1 if arm=="auto" else .01,rtol=1e-6)
    from football_rl.official import rng_state
    init=dict(rng=rng_state(model), stream=env.stream.bit_generator.state,
              components=[learner_digest(net,[]) for net in (model.actor,model.critic,model.critic_target)],
              temperature_adam={k:v for k,v in model.ent_coef_optimizer.param_groups[0].items() if k!="params"})
    json_new(folder/"initial.json",init)
    barrier("initialized")
    for step in STEPS:
        if step:
            if step==10240:
                model.learn(512,reset_num_timesteps=False)
                require(model.num_timesteps==512 and model._n_updates==0,"warm-up budget")
                barrier("warmup")
                model.learn(9728,reset_num_timesteps=False)
            else:
                model.learn(10240,reset_num_timesteps=False)
        require(model.num_timesteps==step and model._n_updates==max(0,step-512),"learning budget")
        payload=state_bytes(model,env)
        path=folder/f"snapshot-{step}.pt"
        with path.open("xb") as f:
            f.write(payload)
        h=hashlib.sha256(payload).hexdigest()
        modes=[(module,module.training) for module in model.policy.modules()]
        with torch.inference_mode():
            probe=model.predict(np.zeros(14,np.float32),deterministic=True)[0]
        for module,training in modes:
            module.training=training
        json_new(path.with_suffix(".json"),dict(sha256=h,learner_sha256=learner_digest(
            model.policy,[model.log_ent_coef]),probe=probe.tobytes().hex()))
        for bank in (("diagnostic","fresh") if step==40960 else ("diagnostic",)):
            subprocess.run([sys.executable,"-IB",str(__file__),"--snapshot",str(path),
                            "--digest",h,"--bank",bank],check=True)
        require(hashlib.sha256(state_bytes(model,env)).hexdigest()==h and sha_file(path)==h,
                "evaluation isolation")
    env.close()


def barrier(stage):
    print(stage,flush=True)
    require(sys.stdin.readline().strip()=="continue","paired worker release")


def pair(seed):
    workers=[]
    arms=("auto","auto_0.01")
    try:
        for arm in arms:
            proc=subprocess.Popen([sys.executable,"-IB",str(__file__),"--worker",str(seed),"--arm",arm],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,start_new_session=True)
            workers.append(proc)
            require(proc.stdout.readline().strip()=="initialized","initial barrier")
        for phase,filename in (("initialized","initial.json"),("warmup","warmup.sha256")):
            files=[ART/f"{seed}-{arm}"/filename for arm in arms]
            require(files[0].read_bytes()==files[1].read_bytes(),"paired "+phase)
            for proc in workers:
                proc.stdin.write("continue\n")
                proc.stdin.flush()
                if phase=="initialized":
                    require(proc.stdout.readline().strip()=="warmup","warm-up barrier")
                else:
                    require(proc.wait()==0,"cell execution")
    finally:
        for proc in workers:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--released-six-cells",action="store_true")
    group.add_argument("--worker",type=int,choices=(101,102,103))
    ap.add_argument("--arm",choices=("auto","auto_0.01"))
    group.add_argument("--snapshot",type=Path)
    ap.add_argument("--digest")
    ap.add_argument("--bank",choices=("diagnostic","fresh"))
    args=ap.parse_args()
    checked_sources()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.worker:
        cell(json.loads(CONFIG.read_text()),args.worker,39000+args.worker,args.arm)
        return
    if args.snapshot:
        evaluate(args.snapshot,args.digest,args.bank)
        return
    ART.mkdir(parents=True,exist_ok=False)
    def timeout(*_):
        raise TimeoutError("D1 combined 90-minute ceiling")
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(5400)
    try:
        for seed in (101,102,103):
            pair(seed)
        from analysis_d1 import report
        json_new(ART/"analysis.json",report(ART))
    except BaseException as exc:
        json_new(ART/"stopped.json",dict(failure=repr(exc)))
        raise
    finally:
        signal.alarm(0)


if __name__=="__main__":
    main()
