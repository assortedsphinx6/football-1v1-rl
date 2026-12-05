"""Prospective C1 runner. No execution is authorized by the static registration."""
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
STAGES = {"diagnostic": (950000000, 950000064), "assessment": (950001000, 950001128)}
KEEPERS = ("greedy", "rush", "ppo-s0", "ppo-s1", "ppo-s2", "sac-s0", "sac-s1", "sac-s2")
ARMS = ("direct", "adaptive")
OUTCOMES = ("goal", "save", "interception", "miss")
ART = ROOT / "artifacts/c1-aim-rules-v2"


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
    checked=False
    def act(obs):
        nonlocal checked
        a=policy.predict(obs,deterministic=True)[0]
        if not checked:
            x=torch.from_numpy(obs[None])
            if algo=="ppo":
                native=policy.get_distribution(x).mode().numpy()
            else:
                mu,sd,kw=policy.actor.get_action_dist_params(x)
                native=policy.actor.action_dist.proba_distribution(mu,sd,**kw).mode().numpy()
            native=policy.unscale_action(native) if policy.squash_output else np.clip(native,-1,1)
            require(np.array_equal(a,native[0]),"independent native mode / predict parity")
            checked=True
        return a
    return act,state_hash


def same_arrays(x,y):
    return x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()


def snapshot(s):
    # Encode float64 bit patterns, including signed zero, and the full terminal/target state.
    return tuple(x.tobytes() if isinstance(x,np.ndarray) else
                 np.float64(x).tobytes() if isinstance(x,float) else x for x in astuple(s))


def pair(envs, sid, label, act, counts, cap, canonical):
    from football_rl.geometry import DISTANCE_SQ_ATOL
    from football_rl.opponents import adaptive_target
    obs=[]
    for arm,e in zip(ARMS,envs,strict=True):
        require(counts["resets"]<cap,"encounter cap")
        counts["resets"]+=1
        x,info=e.reset(seed=sid,options={"scenario_id":sid})
        require(info["scenario_id"]==sid and info["opponent_id"]==arm and e.steering is None
                and e.bank is None and e.contact_enabled,"reset binding")
        obs.append(x)
    latent=np.asarray(astuple(envs[0].scenario),dtype="<f8").tobytes()
    require(latent==np.asarray(astuple(envs[1].scenario),dtype="<f8").tobytes(),"physical latents")
    latent_hash=hashlib.sha256(latent).hexdigest()
    require(canonical.setdefault(sid,latent_hash)==latent_hash,"across-keeper latents")
    done=[False,False]
    prefix=hashlib.sha256()
    release=None
    contact_checked=0
    terminal_info=[None,None]
    release_obs_hash=None
    while not all(done):
        pre=release is None
        if pre:
            require(not any(done) and not any(e.state.shot for e in envs)
                    and snapshot(envs[0].state)==snapshot(envs[1].state) and same_arrays(*obs),"paired incoming state")
        actions=[None if finished else np.asarray(act(x)) for finished,x in zip(done,obs,strict=True)]
        if pre:
            require(same_arrays(*actions),"paired incoming command")
            s=envs[0].state
            c=envs[0].config
            delta=s.ball-s.keeper
            overlap=delta@delta<=c.reach**2+DISTANCE_SQ_ATOL
            releasing=not overlap and (c.length-s.ball[0]<=envs[0].scenario.release_distance or s.time>=c.dribble_deadline)
            prefix.update(obs[0].tobytes()+actions[0].tobytes())
            if releasing:
                release=s.steps+1
                release_obs_hash=hashlib.sha256(obs[0].tobytes()).hexdigest()
                aim=envs[0].scenario.target_y
                targets=(aim,adaptive_target(s.ball,s.keeper,c,aim))
        for j,e in enumerate(envs):
            if done[j]:
                continue
            require(e.state.steps<160 and counts["steps"]<160*cap,"transition cap")
            require(actions[j].shape==(2,) and np.isfinite(actions[j]).all() and (abs(actions[j])<=1).all(),"command")
            counts["steps"]+=1
            obs[j],reward,term,trunc,info=e.step(actions[j])
            done[j]=bool(term or trunc)
            if done[j]:
                terminal_info[j]=info
            require(not trunc and reward==info["base_reward"] and
                    (not done[j] or info["outcome"] in OUTCOMES),f"unresolved or malformed encounter {sid}/{label}/{ARMS[j]}: {info!r}")
        if pre:
            if releasing:
                require(all(e.state.shot and e.state.target_y==y for e,y in zip(envs,targets,strict=True)),
                        "release branch or target")
            else:
                require(snapshot(envs[0].state)==snapshot(envs[1].state) and done[0]==done[1]
                        and not any(e.state.shot for e in envs),"pre-release contact/state mismatch")
                if overlap:
                    require(done[0] and envs[0].state.time==s.time and
                            terminal_info[0]["event_fraction"]==0,"initial contact precedence")
                if done[0]:
                    require(terminal_info[0]["event_fraction"]==terminal_info[1]["event_fraction"],"contact time")
                    require(envs[0].state.outcome=="interception","pre-release terminal")
                    contact_checked=1
    outcomes=[e.state.outcome for e in envs]
    require(all((o=="interception")==bool(contact_checked) for o in outcomes),"survivor mismatch")
    counts["completed"]+=2
    return dict(scenario_id=sid,keeper=label,latents_sha256=latent_hash,prefix_sha256=prefix.hexdigest(),
                release_step=release,release_observation_sha256=release_obs_hash,paired_interception=contact_checked,arms={
                    arm:dict(outcome=e.state.outcome,steps=e.state.steps,shot=bool(e.state.shot),target_y=e.state.target_y,
                             terminal_fraction=terminal_info[j]["event_fraction"])
                    for j,(arm,e) in enumerate(zip(ARMS,envs,strict=True))})


def summarize(rows,ids):
    results={}
    for label in KEEPERS:
        selected=[r for r in rows if r["keeper"]==label]
        require([r["scenario_id"] for r in selected]==list(ids),"missing/duplicate paired ID")
        arms={}
        scores=[]
        for arm in ARMS:
            outcomes=[r["arms"][arm]["outcome"] for r in selected]
            tally=Counter(outcomes)
            n=len(ids)
            shots=n-tally["interception"]
            require(shots==sum(r["arms"][arm]["shot"] for r in selected),"release denominator")
            arms[arm]=dict(counts={k:tally[k] for k in (*OUTCOMES,"truncated")},assigned=n,resolved=n,
                           prevention=(n-tally["goal"])/n,shots=shots,
                           conditional_save=tally["save"]/shots if shots else None)
            scores.append(np.asarray([int(o!="goal") for o in outcomes]))
        delta=scores[1]-scores[0]
        gain=int((delta==1).sum())
        loss=int((delta==-1).sum())
        require(gain-loss==int(delta.sum()),"discordance")
        rng=np.random.default_rng(3316508)
        boot=delta[rng.integers(0,n,(20000,n))].mean(axis=1)
        survivor=[r for r in selected if r["release_step"] is not None]
        conditional_delta=(sum(int(r["arms"]["adaptive"]["outcome"]=="save")-int(r["arms"]["direct"]["outcome"]=="save")
                               for r in survivor)*100/len(survivor)) if survivor else None
        results[label]=dict(arms=arms,conditional_save_delta_pp=conditional_delta,gain=gain,loss=loss,both_prevent=int((scores[0]*scores[1]).sum()),
                            both_goal=int(((1-scores[0])*(1-scores[1])).sum()),
                            paired_delta_pp=100*float(delta.mean()),ci95_pp=(100*np.quantile(boot,[.025,.975])).tolist(),
                            outcome_delta_pp={k:100*(arms["adaptive"]["counts"][k]-arms["direct"]["counts"][k])/n
                                              for k in OUTCOMES})
    return results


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
    contract = runpy.run_path(str(HERE/"contract.py"))
    expected = {name:read(ROOT/"results/m3_official"/name/"run.json")["reloaded_parameters_sha256"]
                for name in KEEPERS[2:]}
    seal_hash = sha(HERE/"registration.json")
    stopped = HERE.parent/"gate_c1/diagnostic/checks.json"
    require(sha(stopped)=="ce2942e87f8b937555c09b85e6d7ae66569dd9ab5ad6badfb47ff72077dca6f8","v1 custody")
    prior=read(stopped)["seconds"]
    def validate(receipt, folder, phase, n, spent):
        contract["validate"](receipt, folder, "c1-v2", phase, seal_hash, expected, n,
                             ("summary.json","pairs.jsonl"), spent, 1800)
    if stage=="assessment":
        diag=ART/"diagnostic"/"checks.json"
        require(args.accepted_diagnostic_sha256==sha(diag),"accepted diagnostic receipt required")
        prev=read(diag)
        validate(prev, diag.parent, "diagnostic", 1024, prior)
        prior += prev["seconds"]
    def timeout(*_):
        raise TimeoutError("combined 1800-second cap")
    remaining=1800-prior-(time.monotonic()-started)
    require(remaining>0,"combined elapsed budget")
    signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,remaining)
    output=ART/stage
    contract["new_output"](output)
    counts=dict(resets=0,completed=0,steps=0)
    receipt=dict(version="c1-v2",stage=stage,status="started",counts=counts,prior_seconds=prior,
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
        from football_rl.evaluation import greedy,positioning_keeper
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cfg=read(ROOT/"configs/m3_official.json")
        pitch=PitchConfig(**cfg["pitch"])
        envs=[FootballEnv(config=pitch,opponent=arm) for arm in ARMS]
        policies={"greedy":greedy(pitch),"rush":positioning_keeper(pitch,"rush")}
        state_checks={}
        ids=range(*STAGES[stage])
        cap=len(ids)*2*len(KEEPERS)
        rows=[]
        canonical={}
        with torch.inference_mode(), (output/"pairs.jsonl").open("x") as ledger:
            for name in KEEPERS[2:]:
                path,=[v for k,v in paths.items() if k.startswith("official-01/"+name+"/")]
                policies[name],state_checks[name]=model(name,cfg,envs[0].observation_space,envs[0].action_space,path)
                record_state_check(output, receipt, "initial", name, state_checks[name])
            for sid in ids:
                for name in KEEPERS:
                    receipt["current_pair"]=[sid,name]
                    row=pair(envs,sid,name,policies[name],counts,cap,canonical)
                    ledger.write(json.dumps(row,allow_nan=False)+"\n")
                    ledger.flush()
                    rows.append(row)
                save(output/"checks.json",receipt)
        require(counts["resets"]==counts["completed"]==cap and counts["steps"]==
                sum(a["steps"] for r in rows for a in r["arms"].values()),"ledger counters")
        for name, check in state_checks.items():
            record_state_check(output, receipt, "final", name, check)
        require(all(sha(p)==hashes[k] for k,p in paths.items()),"on-disk drift")
        save(output/"summary.json",summarize(rows,ids))
        receipt["outputs"]={k:sha(output/k) for k in ("summary.json","pairs.jsonl")}
        require(prior+time.monotonic()-started<1800,"combined cap")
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
