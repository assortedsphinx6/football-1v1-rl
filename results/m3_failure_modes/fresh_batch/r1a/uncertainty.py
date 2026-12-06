"""Exploratory paired ID-cluster intervals on the saved R1 classifications."""
from pathlib import Path
import csv
import numpy as np

p=Path(__file__).resolve().parent
rows=list(csv.DictReader((p/"landmarks.csv").open()))
result=[]
for stage in ("diagnostic","assessment"):
    cells=[r for r in rows if r["stage"]==stage]
    ids=sorted({int(r["id"]) for r in cells})
    rng=np.random.default_rng(3316510)
    ix=np.concatenate([2*rng.integers(32,size=(20000,32))+s for s in (0,1)],axis=1)
    for k in sorted({r["keeper"] for r in cells}):
        groups=[sorted((r for r in cells if r["keeper"]==k and r["mode"]==m),key=lambda r:int(r["id"]))
                for m in ("0","1")]
        for metric in ("pre_gap_median","opportunity_utilization","unavoidable_fraction_of_goals","residual_fraction_of_goals"):
            def arm(g,i):
                if metric=="pre_gap_median":
                    return np.median(np.array([float(r["actual_pre_min_m"]) for r in g])[i],axis=-1)
                if metric=="opportunity_utilization":
                    denom=np.array([r["opportunity"]=="feasible" for r in g])
                    numer=np.array([r["outcome"]=="interception" for r in g])
                else:
                    denom=np.array([r["outcome"]=="goal" for r in g])
                    status="impossible" if metric.startswith("unavoidable") else "feasible"
                    numer=denom & np.array([r["flight_certificate"]==status for r in g])
                a,b=numer[i].sum(axis=-1),denom[i].sum(axis=-1)
                return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
            delta=arm(groups[1],ix)-arm(groups[0],ix)
            lo,hi=np.nanquantile(delta,[.025,.975])
            value=arm(groups[1],np.arange(64))-arm(groups[0],np.arange(64))
            result.append(dict(stage=stage,keeper=k,metric=metric,stochastic_minus_deterministic=value,
                               lower=lo,upper=hi,defined_replicates=np.isfinite(delta).sum()))
with (p/"paired_intervals.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=result[0],lineterminator="\n");w.writeheader();w.writerows(result)
