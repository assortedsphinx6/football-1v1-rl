"""Prospective C2 runner. No execution is authorized by the static registration."""
import argparse
from collections import Counter
from dataclasses import astuple
import hashlib
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import sysconfig
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STAGES = {"diagnostic": (950010000, 950010064), "assessment": (950011000, 950011064)}
KEEPERS = ("ppo-s0", "ppo-s1", "ppo-s2", "sac-s0", "sac-s1", "sac-s2")
ARMS = ("direct", "adaptive")
OUTCOMES = ("goal", "save", "interception", "miss")
ART = ROOT / "artifacts/c2-deployment-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n")
    tmp.replace(path)


def authenticate(zip_root):
    ref = HERE.parent/"gate_b2/outputs/provenance.json"
    require(sha(ref)=="3569d736efcb095a477435068c20a2dfddad769b47f7ae6da2776de67d11f59e","B2 receipt")
    b2 = read(ref)
    require({k:version(k) for k in b2["versions"]}==b2["versions"] and sys.version_info[:2]==(3,11),"runtime")
    paths = {}
    for k,h in b2["inputs_before"].items():
        if k.startswith("official-01/"):
            p = zip_root/k.removeprefix("official-01/")
        elif k.startswith("site-packages/"):
            p = Path(sysconfig.get_paths()["purelib"])/k.removeprefix("site-packages/")
        else:
            p = ROOT/k
        require(sha(p)==h,"input digest "+k)
        paths[k]=p
    return paths,b2["inputs_before"]


def verified_state_hash(policy, extra, expected):
    import torch
    with torch.inference_mode():
        digest = hashlib.sha256()
        for tensor in (*policy.state_dict().values(), *extra):
            value = tensor.detach()
            require(torch.isfinite(value).all(), "nonfinite model")
            digest.update(value.numpy().tobytes())
        actual = digest.hexdigest()
        require(actual == expected, "frozen learner identity")
        return actual


def record_state_check(output, receipt, phase, name, check):
    receipt["last_state_check"] = {"phase": phase, "endpoint": name}
    actual = check()
    receipt.setdefault(f"{phase}_state_sha256", {})[name] = actual
    save(output/"checks.json", receipt)


def model(name, cfg, obs_space, action_space, archive):
    from football_rl.ppo_actions import TransformedPolicy
    from stable_baselines3.sac.policies import SACPolicy
    algo = name.split("-")[0]
    record = read(ROOT/"results/m3_official"/name/"run.json")
    with zipfile.ZipFile(archive) as z:
        def tensors(key):
            return torch.load(io.BytesIO(z.read(key)),map_location="cpu",weights_only=True)
        weights = tensors("policy.pth")
        temp = [] if algo=="ppo" else [tensors("pytorch_variables.pth")["log_ent_coef"]]
    policy = (TransformedPolicy if algo=="ppo" else SACPolicy)(
        obs_space,action_space,lambda _:0.,optimizer_class=lambda *args,**kwargs:None,**cfg[algo]["policy_kwargs"])
    expected = policy.state_dict()
    require(expected.keys()==weights.keys() and all(v.shape==expected[k].shape and v.dtype==expected[k].dtype
                                                   for k,v in weights.items()),"tensor schema")
    policy.load_state_dict(weights,strict=True)
    policy.set_training_mode(False)
    policy.requires_grad_(False)
    def state_hash():
        return verified_state_hash(policy, temp, record["reloaded_parameters_sha256"])
    return policy,state_hash


def snapshot(s):
    # Encode float64 bit patterns, including signed zero, and the full terminal/target state.
    return tuple(x.tobytes() if isinstance(x,np.ndarray) else
                 np.float64(x).tobytes() if isinstance(x,float) else x for x in astuple(s))


def main():
    global np,torch
    started=time.monotonic()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--released-stage",choices=STAGES,required=True)
    ap.add_argument("--official-zips",type=Path,required=True)
    ap.add_argument("--accepted-diagnostic-sha256")
    args=ap.parse_args()
    stage=args.released_stage
    seal=read(HERE/"registration.json")
    for key,h in seal["sha256"].items():
        require(sha(HERE/key)==h,"registration integrity "+key)
    contract = runpy.run_path(str(HERE.parent/"gate_c1_v2/contract.py"))
    expected = {name:read(ROOT/"results/m3_official"/name/"run.json")["reloaded_parameters_sha256"]
                for name in KEEPERS}
    seal_hash = sha(HERE/"registration.json")
    prior = 0.
    def validate(receipt, folder, phase, n, spent):
        contract["validate"](receipt, folder, "c2-v1", phase, seal_hash, expected, n,
                             ("summary.json","encounters.jsonl"), spent, 1200)
    if stage=="assessment":
        diag=ART/"diagnostic"/"checks.json"
        require(args.accepted_diagnostic_sha256==sha(diag),"accepted diagnostic receipt required")
        prev=read(diag)
        validate(prev, diag.parent, "diagnostic", 768, prior)
        prior += prev["seconds"]
    def timeout(*_):
        raise TimeoutError("combined 1200-second cap")
    remaining=1200-prior-(time.monotonic()-started)
    require(remaining>0,"combined elapsed budget")
    signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,remaining)
    output=ART/stage
    contract["new_output"](output)
    counts=dict(resets=0,completed=0,steps=0)
    receipt=dict(version="c2-v1",stage=stage,status="started",counts=counts,prior_seconds=prior,
                 registration_sha256=sha(HERE/"registration.json"))
    try:
        save(output/"checks.json",receipt)
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                    "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
            os.environ[key]="1"
        sys.path.insert(0,str(ROOT/"src"))
        paths,hashes=authenticate(args.official_zips)
        contract["guard_imports"](paths)
        import numpy as np
        import torch
        from football_rl.config import PitchConfig
        from football_rl.env import FootballEnv
        from football_rl.env import bounded_action
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cfg=read(ROOT/"configs/m3_official.json")
        pitch=PitchConfig(**cfg["pitch"])
        metrics=runpy.run_path(str(HERE/"measures.py"))
        envs=[FootballEnv(config=pitch,opponent=arm) for arm in ("direct","dribbling")]
        policies={}
        state_checks={}
        ids=range(*STAGES[stage])
        cap=len(ids)*2*len(KEEPERS)
        rows=[]
        durations=np.empty((len(ids),6,2))
        with torch.inference_mode(), (output/"encounters.jsonl").open("x") as ledger:
            for name in KEEPERS:
                path,=[v for k,v in paths.items() if k.startswith("official-01/"+name+"/")]
                policies[name],state_checks[name]=model(name,cfg,envs[0].observation_space,envs[0].action_space,path)
                record_state_check(output, receipt, "initial", name, state_checks[name])
            for idx,sid in enumerate(ids):
                e=envs[sid%2]
                reference=None
                for k,name in enumerate(KEEPERS):
                    for mode in (0,1):
                        receipt["current"]=[sid,name,mode]
                        require(counts["resets"]<cap,"reset cap")
                        counts["resets"]+=1
                        obs,info=e.reset(seed=sid,options={"scenario_id":sid})
                        require(info["scenario_id"]==sid and e.bank is None and e.contact_enabled and
                                info["opponent_id"]==("direct","dribbling")[sid%2],"reset")
                        witness=(astuple(e.scenario),astuple(e.steering) if e.steering else None,
                                 snapshot(e.state),obs.tobytes())
                        if reference is None:
                            reference=witness
                        require(reference==witness,"paired reset")
                        trace=[]
                        streak=longest=0.
                        while True:
                            old=e.state
                            require(old.steps<160 and counts["steps"]<cap*160,"step cap")
                            cmd=metrics["action"](policies[name],obs,name.startswith("sac"),mode,sid,old.steps)
                            require(np.isfinite(cmd).all() and (abs(cmd)<=1).all(),"action")
                            counts["steps"]+=1
                            obs,reward,term,trunc,info=e.step(cmd)
                            m=metrics["interval"](old,e.state,bounded_action(cmd),pitch.keeper_speed,streak)
                            require(not trunc and reward==info["base_reward"] and
                                    abs(m["dt"]-pitch.dt*info.get("event_fraction",1.))<1e-10,"step contract")
                            streak=m["streak"]
                            longest=max(longest,streak)
                            trace.append(dict(**m,command=cmd.tolist(),ball=old.ball.tolist(),keeper=old.keeper.tolist(),
                                              displacement=(e.state.keeper-old.keeper).tolist(),shot=old.shot,
                                              event_fraction=info.get("event_fraction",1.)))
                            if term:
                                break
                        require(info["outcome"] in OUTCOMES,"terminal")
                        row=dict(id=sid,keeper=name,stochastic=mode,outcome=info["outcome"],longest=longest,
                                 initial_digest=hashlib.sha256(repr(witness).encode()).hexdigest(),
                                 min_gap=min(m["gap"] for m in trace), steps=len(trace),
                                 possession_seconds=sum(m["dt"] for m in trace if m["eligible"]))
                        ledger.write(json.dumps(dict(**row,trace=trace),allow_nan=False)+"\n")
                        ledger.flush()
                        counts["completed"]+=1
                        durations[idx,k,mode]=longest
                        rows.append(row)
                save(output/"checks.json",receipt)
        require(len({(r["id"],r["keeper"],r["stochastic"]) for r in rows})==cap and
                sum(r["steps"] for r in rows)==counts["steps"],"census")
        for name, check in state_checks.items():
            record_state_check(output, receipt, "final", name, check)
        require(all(sha(p)==hashes[k] for k,p in paths.items()),"on-disk drift")
        summary=metrics["analysis"](durations,np.random.default_rng(3316510))
        summary["outcomes"]={}
        for name in KEEPERS:
            selected=[r for r in rows if r["keeper"]==name]
            for outcome in ("interception","save","prevention"):
                values=np.array([r["outcome"]!="goal" if outcome=="prevention" else
                                 r["outcome"]==outcome for r in selected],dtype=int).reshape(-1,2)
                delta=values[:,1]-values[:,0]
                summary["outcomes"][name+"/"+outcome]=dict(rates=values.mean(axis=0).tolist(),
                    gains=int((delta==1).sum()),losses=int((delta==-1).sum()))
        save(output/"summary.json",summary)
        receipt["outputs"]={k:sha(output/k) for k in ("summary.json","encounters.jsonl")}
        require(prior+time.monotonic()-started<1200,"combined cap")
        receipt.update(seconds=time.monotonic()-started,status="passed")
        validate(receipt, output, stage, cap, prior)
    except BaseException as exc:
        receipt.update(status="stopped",failure=repr(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        if receipt["status"] != "passed":
            receipt["seconds"]=time.monotonic()-started
        save(output/"checks.json",receipt)


if __name__=="__main__":
    main()
