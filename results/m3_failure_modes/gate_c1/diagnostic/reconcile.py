"""Reconcile saved C1 pairs using counts and exact rational identities. No project imports."""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
import sysconfig

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
RAW=ROOT/"artifacts/c1-aim-rules-v1/diagnostic"
KEEPERS=["greedy","rush",*[f"{a}-s{i}" for a in ("ppo","sac") for i in range(3)]]
ARMS=["direct","adaptive"]
CODES=["goal","save","interception","miss","truncated"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def csvout(out,name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(out):
    checks=json.loads((RAW/"checks.json").read_bytes())
    assert checks["status"]=="stopped" and checks["stage"]=="diagnostic"
    assert checks["registration_sha256"]==sha(HERE.parent/"registration.json")
    assert not (RAW/"summary.json").exists() and "final_state_sha256" not in checks
    assert sha(RAW/"pairs.jsonl")=="85af5a4b02d31f9794352be5e8d5ab29fd5bdcb44014718d59f6db8636b1ec83"
    assert sha(RAW/"checks.json")=="ce2942e87f8b937555c09b85e6d7ae66569dd9ab5ad6badfb47ff72077dca6f8"
    pairs=[json.loads(line) for line in (RAW/"pairs.jsonl").read_text().splitlines()]
    ids=list(range(950000000,950000064))
    assert [(r["scenario_id"],r["keeper"]) for r in pairs]==[(i,k) for i in ids for k in KEEPERS]
    latents={}
    compact=[]
    for r in pairs:
        sid=r["scenario_id"]
        assert latents.setdefault(sid,r["latents_sha256"])==r["latents_sha256"]
        assert all(re.fullmatch("[a-f0-9]{64}",r[k]) for k in ("latents_sha256","prefix_sha256"))
        release=r["release_step"]
        assert (release is None)==(r["release_observation_sha256"] is None)
        if release is not None:
            assert re.fullmatch("[a-f0-9]{64}",r["release_observation_sha256"])
        assert set(r["arms"])==set(ARMS)
        compact_row=dict(scenario_id=sid,keeper=r["keeper"],release_step=release)
        for arm in ARMS:
            a=r["arms"][arm]
            assert a["shot"]==(release is not None)==(a["outcome"]!="interception")
            assert r["paired_interception"]==int(not a["shot"])
            assert a["outcome"] in CODES[:4] and 0<=a["terminal_fraction"]<=1 and 1<=a["steps"]<=160
            assert (release is None and a["target_y"] is None) or (release is not None and
                    1<=release<=a["steps"] and abs(a["target_y"])<=3.4)
            if arm=="adaptive" and release is not None:
                assert min(abs(a["target_y"]-v) for v in [-3.4,-1.7,0,1.7,3.4])<1e-12
            compact_row[arm]=a["outcome"]
            compact_row[arm+"_steps"]=a["steps"]
        if release is None:
            assert r["arms"]["direct"]==r["arms"]["adaptive"]
        compact.append(compact_row)
    assert len(set(latents.values()))==len(ids)
    arm_rows,contrasts=[],[]
    for k in KEEPERS:
        cell=[p for p in compact if p["keeper"]==k]
        n=len(cell)
        estimates={}
        for arm in ARMS:
            c=Counter(r[arm] for r in cell)
            released=sum(r["release_step"] is not None for r in cell)
            assert released==n-c["interception"]==sum(c[v] for v in ("goal","save","miss"))
            prevented=c["save"]+c["miss"]+c["interception"]
            p=Fraction(prevented,n)
            cond=Fraction(c["save"]+c["miss"],released) if released else None
            save=Fraction(c["save"],released) if released else None
            assert p==Fraction(c["interception"],n)+(Fraction(released,n)*cond if released else 0)
            estimates[arm]=(p,cond,c)
            arm_rows.append(dict(keeper=k,arm=arm,assigned=n,resolved=n,released=released,
                **{v:c[v] for v in CODES},steps=sum(r[arm+"_steps"] for r in cell),prevention=float(p),
                save_given_release=None if save is None else float(save),
                prevention_given_release=None if cond is None else float(cond)))
        a,ac,at=estimates["adaptive"]
        d,dc,dt=estimates["direct"]
        assert a-d==(Fraction(released,n)*(ac-dc) if released else 0)
        cases=Counter((r["direct"]!="goal",r["adaptive"]!="goal") for r in cell)
        four=dict(gain=cases[False,True],loss=cases[True,False],both_prevent=cases[True,True],both_goal=cases[False,False])
        assert sum(four.values())==n
        assert Fraction(four["gain"]-four["loss"],n)==a-d
        # Count gains/losses in resampled ID rows rather than reusing runner summaries.
        pos=np.array([r["direct"]=="goal" and r["adaptive"]!="goal" for r in cell])
        neg=np.array([r["adaptive"]=="goal" and r["direct"]!="goal" for r in cell])
        ind=np.random.Generator(np.random.PCG64(3316508)).integers(0,n,size=(20000,n))
        vals=np.sort((pos[ind].sum(1)-neg[ind].sum(1))*100/n)
        lo,hi=np.percentile(vals,[2.5,97.5],method="linear")
        effect=float(100*(a-d))
        direct_delta=pos.astype(int)-neg.astype(int)
        alt=100*np.quantile(direct_delta[ind].mean(axis=1),[.025,.975])
        assert np.allclose([lo,hi],alt,rtol=0,atol=1e-12)
        contrasts.append(dict(keeper=k,**four,delta_pp=effect,lower_pp=lo,upper_pp=hi,
            released=released,conditional_prevention_delta_pp=float(100*(ac-dc)) if released else None))
    steps=sum(r["steps"] for r in arm_rows)
    assert checks["counts"]==dict(resets=len(compact)*2,completed=len(compact)*2,steps=steps)
    b=json.loads((HERE.parents[1]/"gate_b2/outputs/provenance.json").read_bytes())
    for key,h in b["inputs_before"].items():
        if key.startswith("official-01/"): p=Path(b["official_zip_root"])/key.removeprefix("official-01/")
        elif key.startswith("site-packages/"): p=Path(sysconfig.get_paths()["purelib"])/key.removeprefix("site-packages/")
        else: p=ROOT/key
        assert sha(p)==h,key
    csvout(out,"paired_outcomes.csv",compact)
    csvout(out,"physical_starts.csv",[dict(scenario_id=i,latents_sha256=h) for i,h in latents.items()])
    csvout(out,"outcomes.csv",arm_rows)
    csvout(out,"contrasts.csv",contrasts)
    result=dict(diagnostic_checks_sha256=sha(RAW/"checks.json"),raw_ledger_sha256=sha(RAW/"pairs.jsonl"),
                runner_status=checks["status"],final_in_memory_identity="unverified",
                checkpoint_zips={k:v for k,v in b["inputs_before"].items() if k.startswith("official-01/")},inputs_rehashed=len(b["inputs_before"]),pairs=len(compact),
                distinct_latents=len(latents),encounters=len(compact)*2,steps=steps,
                unique_keys=True,all_decompositions_exact=True,bootstrap_reconciled=True)
    (out/"reconciliation.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    audit(Path(sys.argv[1]))
