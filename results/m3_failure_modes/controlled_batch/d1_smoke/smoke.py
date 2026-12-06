"""Mechanical-only driver. Separate owner release required before invocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
D1=HERE.parents[1]/"gate_d1"
ART=ROOT/"artifacts/d1-mechanical-v1"
SEED,STREAM=141,39441
TRAIN=(950040000,950041024)
EVAL=950041024
ARMS=("auto","auto_0.01")


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    with path.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


def child_args(*args):
    return [sys.executable,"-IB",str(Path(__file__).resolve()),*args]


def bind():
    sys.path.insert(0,str(D1))
    import run as d
    d.checked_sources()
    d.torch.set_num_threads(1)
    d.torch.set_num_interop_threads(1)
    return d


def evaluate(arm):
    d=bind()
    folder=ART/arm
    path=folder/"snapshot.pt"
    meta=json.loads((folder/"snapshot.json").read_bytes())
    check(digest(path)==meta["sha256"],"snapshot hash")
    data=d.torch.load(path,map_location="cpu",weights_only=False)
    cfg=json.loads(d.CONFIG.read_bytes())
    env=d.FootballEnv(d.PitchConfig(**cfg["pitch"]),opponent="direct")
    policy=d.SACPolicy(env.observation_space,env.action_space,lambda _:0.,**cfg["sac"]["policy_kwargs"])
    policy.load_state_dict(data["policy"],strict=True)
    policy.set_training_mode(False)
    d.VERIFY(policy,[data["temperature"]],meta["learner"])
    with d.torch.inference_mode():
        probe=policy.predict(d.np.zeros(14,d.np.float32),deterministic=True)[0]
        check(probe.tobytes().hex()==meta["probe"],"reload probe")
        obs,info=env.reset(seed=EVAL,options={"scenario_id":EVAL})
        check(info["scenario_id"]==EVAL and info["opponent_id"]=="direct","matched eval ID")
        start=hashlib.sha256(obs.tobytes()).hexdigest()
        for step in range(1,161):
            obs,_,term,trunc,info=env.step(policy.predict(obs,deterministic=True)[0])
            check(not trunc,"truncation")
            if term:
                break
        else:
            raise ValueError("evaluation cap")
    d.VERIFY(policy,[data["temperature"]],meta["learner"])
    write(folder/"evaluation.json",dict(id=EVAL,steps=step,outcome=info["outcome"],initial_obs=start))
    env.close()


def worker(arm):
    d=bind()
    import numpy as np
    from trace_d1 import BATCH,INSERT
    from football_rl.official import rng_state

    class Env(d.ResearchEnv):
        def reset(self,**kwargs):
            sid=int(self.stream.integers(*TRAIN))
            self.draws+=1
            self.fixed_opponent=("direct","dribbling")[sid%2]
            return d.FootballEnv.reset(self,seed=sid,options={"scenario_id":sid})

        def step(self,action):
            check(self.transitions<513,"per-arm transition cap")
            self.transitions+=1
            return super().step(action)

    cfg=json.loads(d.CONFIG.read_bytes())
    folder=ART/arm
    folder.mkdir()
    env=Env(d.PitchConfig(**cfg["pitch"]),STREAM)
    env.transitions=0
    model=d.ObservedSAC("MlpPolicy",env,seed=SEED,device="cpu",replay_buffer_class=d.WitnessReplay,
                        replay_buffer_kwargs={"folder":folder},**(cfg["sac"]|{"ent_coef":arm}))
    model.get_env().seed(STREAM)
    opts=(model.actor.optimizer,model.critic.optimizer,model.ent_coef_optimizer)
    check(model.target_entropy==-2 and all(not o.state for o in opts),"initial Adam and target entropy")
    np.testing.assert_allclose(model.log_ent_coef.exp().item(),1 if arm=="auto" else .01,rtol=1e-6)
    write(folder/"init.json",dict(components=[d.learner_digest(n,[]) for n in
          (model.actor,model.critic,model.critic_target)],rng=rng_state(model),
          stream=env.stream.bit_generator.state))
    d.barrier("initialized")
    model.learn(512,reset_num_timesteps=False)
    check(env.transitions==model.num_timesteps==model.replay_buffer.pos==512 and
          model._n_updates==0 and all(not o.state for o in opts),"warm-up")
    d.barrier("warmup")
    model.learn(1,reset_num_timesteps=False)
    check(env.transitions==model.num_timesteps==model.replay_buffer.pos==513 and model._n_updates==1,"update cap")
    counters=[[int(v["step"].item()) for v in o.state.values()] for o in opts]
    check(all(set(steps)=={1} for steps in counters),"actual Adam counters")
    selected=np.fromfile(folder/"minibatches.bin",dtype=BATCH)
    entries=np.fromfile(folder/"insertions.bin",dtype=INSERT)
    check(len(selected)==64 and len(entries)==513 and ((entries["sid"]>=TRAIN[0])&
          (entries["sid"]<TRAIN[1])).all(),"sample and insertion census")
    check(((selected["slot"]>=0)&(selected["slot"]<513)).all() and (selected["env"]==0).all(),"actual slots")
    np.testing.assert_array_equal(entries["reward"][selected["slot"]],selected["reward"])
    path=folder/"snapshot.pt"
    payload=d.state_bytes(model,env)
    with path.open("xb") as f:
        f.write(payload)
    h=hashlib.sha256(payload).hexdigest()
    modes=[(m,m.training) for m in model.policy.modules()]
    with d.torch.inference_mode():
        probe=model.predict(np.zeros(14,np.float32),deterministic=True)[0]
    for m,flag in modes:
        m.training=flag
    write(folder/"snapshot.json",dict(sha256=h,learner=d.learner_digest(model.policy,[model.log_ent_coef]),
                                     probe=probe.tobytes().hex()))
    subprocess.run(child_args("--evaluate",arm),check=True)
    check(hashlib.sha256(d.state_bytes(model,env)).hexdigest()==h==digest(path),"evaluation isolation")
    write(folder/"verified.json",dict(adam_steps=counters,slots=selected["slot"].tolist(),
                                      transitions=env.transitions,snapshot=h))
    env.close()


def supervise():
    ART.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    def timeout(*_):
        raise TimeoutError("300-second combined cap")
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(300)
    procs=[]
    try:
        for arm in ARMS:
            p=subprocess.Popen(child_args("--worker",arm),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                               text=True,start_new_session=True)
            procs.append(p)
            check(p.stdout.readline().strip()=="initialized","initialization")
        for phase,name in (("initialized","init.json"),("warmup","warmup.sha256")):
            check((ART/ARMS[0]/name).read_bytes()==(ART/ARMS[1]/name).read_bytes(),"pair "+phase)
            for p in procs:
                p.stdin.write("continue\n")
                p.stdin.flush()
                if phase=="initialized":
                    check(p.stdout.readline().strip()=="warmup","warm-up barrier")
                else:
                    check(p.wait()==0,"arm completion")
        a,b=[read_json(ART/arm/"evaluation.json") for arm in ARMS]
        check(a["id"]==b["id"]==EVAL and a["initial_obs"]==b["initial_obs"],"matched evaluation")
        files=list(p for p in ART.rglob("*") if p.is_file())
        used=sum(p.stat().st_size for p in files)
        check(used<64*1024**2-65536,"total storage")
        write(ART/"checks.json",dict(status="passed",training_transitions=1026,eval_encounters=2,
              eval_steps=a["steps"]+b["steps"],seconds=time.monotonic()-started,payload_bytes=used,
              files={str(p.relative_to(ART)):digest(p) for p in files}))
    except BaseException as exc:
        write(ART/"stopped.json",dict(status="stopped",failure=repr(exc),seconds=time.monotonic()-started))
        raise
    finally:
        for p in procs:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        signal.alarm(0)


def read_json(path):
    return json.loads(path.read_bytes())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    choice=ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--released-mechanical-only",action="store_true")
    choice.add_argument("--worker",choices=ARMS)
    choice.add_argument("--evaluate",choices=ARMS)
    args=ap.parse_args()
    for name,h in read_json(HERE/"registration.json")["sha256"].items():
        check(digest(HERE/name)==h,"registered source "+name)
    # At most ten files per arm plus the root receipt. Each writer inherits this ceiling.
    cap=2*1024**2
    resource.setrlimit(resource.RLIMIT_FSIZE,(cap,cap))
    if args.worker:
        worker(args.worker)
    elif args.evaluate:
        evaluate(args.evaluate)
    else:
        supervise()
