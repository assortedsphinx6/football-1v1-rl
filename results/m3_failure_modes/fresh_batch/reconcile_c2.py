"""Read only the completed C2 assessment, recompute statistics and publish compact witnesses."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from shutil import copyfile
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
out=here/"gate_c2"
raw=root/"artifacts/c2-deployment-v1/assessment"
load=lambda name:json.loads((raw/name).read_bytes())
checks=load("checks.json")
summary=load("summary.json")
keepers=[f"{a}-s{i}" for a in ("ppo","sac") for i in range(3)]
expected={k:json.loads((root/"results/m3_official"/k/"run.json").read_bytes())["reloaded_parameters_sha256"] for k in keepers}
assert checks["status"]=="passed" and checks["initial_state_sha256"]==checks["final_state_sha256"]==expected
for n,h in checks["outputs"].items():
    assert hashlib.sha256((raw/n).read_bytes()).hexdigest()==h
for n in ("checks.json","summary.json"):
    copyfile(raw/n,out/n)
def save_csv(name,rows):
    with (out/name).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

rows=[]
hashes={}
with (raw/"encounters.jsonl").open() as f:
    for line in f:
        r=json.loads(line)
        t=r.pop("trace")
        assert len(t)==r["steps"] and hashes.setdefault(r["id"],r["initial_digest"])==r["initial_digest"]
        streak=best=0.
        undefined=zero=0
        for m in t:
            delta=np.asarray(m["ball"])-m["keeper"]
            n=np.linalg.norm(delta)
            actual=float(np.dot(m["displacement"],delta)/(m["dt"]*n)) if n and m["dt"] else None
            if actual is None:
                assert m["realized"] is None
                undefined+=1
            else:
                assert np.isclose(actual,m["realized"],atol=1e-10)
            zero+=int(m["dt"]==0)
            streak=streak+m["dt"] if m["eligible"] and actual is not None and actual>=1 else 0.
            best=max(best,streak)
        pre=[m for m in t if m["eligible"]]
        assert np.isclose(best,r["longest"]) and np.isclose(sum(m["dt"] for m in pre),r["possession_seconds"])
        assert min(m["gap"] for m in t)==r["min_gap"]
        rows.append(dict(**r,command_variance=float(np.var([m["command"] for m in pre],axis=0).sum()) if pre else None,pre_release_min_gap=min((m["gap"] for m in pre),default=None),
                         undefined_realized=undefined,zero_duration=zero,zero_separation=sum(m["zero_separation"] for m in t)))
assert [(r["id"],r["keeper"],r["stochastic"]) for r in rows]==[(i,k,m) for i in range(950011000,950011064) for k in keepers for m in (0,1)]
assert checks["counts"]==dict(resets=768,completed=768,steps=sum(r["steps"] for r in rows))
save_csv("encounters.csv",rows)
rng=np.random.default_rng(3316510)
ids=np.r_[np.arange(0,64,2),np.arange(1,64,2)]
ix=np.concatenate([rng.choice(ids[:32],(20000,32)),rng.choice(ids[32:],(20000,32))],axis=1)
contrasts=[]; modes=[]; bootstrap=[]
for j,k in enumerate(keepers):
    cells=[[r for r in rows if r["keeper"]==k and r["stochastic"]==m] for m in (0,1)]
    for mode,cell in enumerate(cells):
        result=dict(keeper=k,mode=("deterministic","stochastic")[mode])
        for key in ("longest","possession_seconds","min_gap","pre_release_min_gap"):
            values=[r[key] for r in cell if r[key] is not None]
            for label,value in zip(("min","q25","median","q75","max"),np.quantile(values,[0,.25,.5,.75,1])):
                result[key+"_"+label]=value
        result["mean_within_encounter_command_variance"]=np.mean([r["command_variance"] for r in cell if r["command_variance"] is not None])
        result["positive_durations"]=sum(r["longest"]>0 for r in cell)
        for key in ("undefined_realized","zero_duration","zero_separation"):
            result[key]=sum(r[key] for r in cell)
        tally=Counter(r["outcome"] for r in cell)
        result.update({s:tally[s] for s in ("interception","save","goal","miss")})
        modes.append(result)
    a,b=[np.array([r["longest"] for r in cell]) for cell in cells]
    dist=np.median(b[ix],axis=1)-np.median(a[ix],axis=1)
    bootstrap.append(dist)
    lo,hi=np.quantile(dist,[.025,.975])
    effect=np.median(b)-np.median(a)
    np.testing.assert_allclose([effect,lo,hi,np.median(b-a)],[summary["per_endpoint"][j],summary["per_endpoint_ci"][0][j],summary["per_endpoint_ci"][1][j],summary["median_paired_difference"][j]])
    row=dict(keeper=k,contrast=effect,lower=lo,upper=hi,median_paired=np.median(b-a))
    for label in ("interception","save","goal","miss","prevention"):
        x,y=[np.array([int(r["outcome"]!="goal" if label=="prevention" else r["outcome"]==label) for r in cell]) for cell in cells]
        row[label+"_gain"]=int((y>x).sum())
        row[label+"_loss"]=int((y<x).sum())
    contrasts.append(row)
np.testing.assert_allclose(np.quantile(np.mean(bootstrap[:3],axis=0),[.025,.975]),summary["ci"])
assert np.isclose(np.mean([r["contrast"] for r in contrasts[:3]]),summary["primary"])
save_csv("by_mode.csv",modes)
save_csv("contrasts.csv",contrasts)
