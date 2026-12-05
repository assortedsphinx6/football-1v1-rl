"""Prospective paired descriptive calculations."""
import json
import numpy as np


def early(curve):
    p0,p1,p2=curve[:3]
    return (p0+2*p1+p2)/4, max(0.,p0-min(p1,p2))


def report(root):
    from trace_d1 import INSERT, OUTCOMES
    result={}
    gains=[]
    for seed in (101,102,103):
        pair={}
        fresh=[]
        for arm in ("auto","auto_0.01"):
            folder=root/f"{seed}-{arm}"
            def scores(step,bank):
                rows=json.loads((folder/f"snapshot-{step}.{bank}.json").read_text())
                start=950020000 if bank=="diagnostic" else 950021000
                if [r[0] for r in rows]!=list(range(start,start+100)):
                    raise ValueError("paired evaluation census")
                return np.array([100.*(r[2]!="goal") for r in rows])
            curve=[float(scores(step,"diagnostic").mean()) for step in (0,10240,20480,30720,40960)]
            auc,decline=early(curve)
            fresh.append(scores(40960,"fresh"))
            entries=np.fromfile(folder/"insertions.bin",dtype=INSERT)
            successes=np.flatnonzero(np.isin(entries["outcome"],[OUTCOMES.index(n) for n in
                                                                  ("interception","save","miss")]))
            pair[arm]=dict(curve_pp=curve,auc_pp=auc,worst_decline_pp=decline,
                           fresh_prevention_pp=float(fresh[-1].mean()),
                           first_prevention_step=int(successes[0])+1 if len(successes) else None,
                           pre_shot_rows=int((entries["phase"]==0).sum()))
        gains.append(pair["auto_0.01"]["auc_pp"]-pair["auto"]["auc_pp"])
        diff=fresh[1]-fresh[0]
        pair.update(auc_gain_pp=gains[-1],fresh_gains=int((diff>0).sum()),fresh_losses=int((diff<0).sum()))
        result[str(seed)]=pair
    return dict(pairs=result,mean_auc_gain_pp=float(np.mean(gains)),
                consistent_rescue=bool(min(gains)>0 and np.mean(gains)>=5))
