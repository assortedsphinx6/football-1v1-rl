"""Read the two authenticated C2 ledgers. No simulator, checkpoint or RNG scenario access."""
from collections import defaultdict,Counter
from pathlib import Path
import csv
import hashlib
import json
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
B=runpy.run_path(str(HERE/"bounds.py"))
H,R,EPS=B["H"],B["R"],B["EPS"]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def save(name,rows):
    with (HERE/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader();w.writerows(rows)


def velocity(trace,i):
    if i==0:
        return np.zeros(2)
    last=trace[i-1]
    assert abs(last["dt"]-H)<1e-10
    return B["outgoing_velocity"](np.array(trace[i]["keeper"]),np.array(last["displacement"]),H)


def process(stage,rows):
    p=ROOT/"artifacts/c2-deployment-v1"/stage
    published=ROOT/"results/m3_failure_modes"/("controlled_batch" if stage=="diagnostic" else "fresh_batch")/"gate_c2/checks.json"
    assert sha(p/"checks.json")==sha(published)
    assert sha(p/"encounters.jsonl")==json.loads(published.read_bytes())["outputs"]["encounters.jsonl"]
    groups=defaultdict(list)
    for line in (p/"encounters.jsonl").read_text().splitlines():
        r=json.loads(line);groups[r["id"]].append(r)
    opportunities=[]
    for sid,group in groups.items():
        # The longest uninterrupted peer possession supplies an observed exogenous
        # path. Verify every other peer's incoming prefix against it.
        paths=[]
        for r in group:
            if r["outcome"]!="interception":
                paths.append([m["ball"] for m in r["trace"] if not m["shot"]])
        assert paths and all(p==paths[0] for p in paths)
        path=paths[0]
        for r in group:
            partial=[m["ball"] for m in r["trace"] if not m["shot"]]
            assert partial==path[:len(partial)]
        lower,upper,j,end=B["possession"](path)
        observed=any(r["outcome"]=="interception" for r in group)
        possible=B["status"](lower,upper)
        if observed:
            assert possible!="impossible"
            possible="feasible"
        opportunities.append(dict(stage=stage,id=sid,opponent=("direct","dribbling")[sid%2],
              release_time=(len(path)-1)*H,lower_m=lower,grid_witness_upper_m=upper,
              witness_step=j,witness_x=end[0],witness_y=end[1],actual_interception=observed,status=possible))
        for r in group:
            trace=r["trace"]
            outcome=r["outcome"]
            t=next((i for i,m in enumerate(trace) if not m["eligible"]),None)
            row=dict(stage=stage,id=sid,opponent=("direct","dribbling")[sid%2],keeper=r["keeper"],
                     mode=r["stochastic"],outcome=outcome,opportunity=possible,
                     actual_pre_min_m=min((m["gap"] for m in trace if m["eligible"]),default=None),
                     release_kx=None,release_ky=None,release_vx=None,release_vy=None,
                     release_closing=None,release_lateral=None,release_to_goal_s=None,
                     first_flight_kx=None,first_flight_ky=None,first_flight_vx=None,first_flight_vy=None,
                     static_ray_m=None,flight_lower_m=None,witness_upper_m=None,control_x=None,
                     control_y=None,witness_seconds=None,flight_certificate="no_first_flight_state")
            for old,new in zip(trace,trace[1:]):
                relative=np.subtract(old["ball"],old["keeper"])
                dr=np.subtract(new["ball"],old["ball"])-old["displacement"]
                gap,_=B["swept"](relative,dr)
                assert abs(gap-old["gap"])<1e-8
            if t is not None:
                old=trace[t]
                k=np.array(old["keeper"]);v=velocity(trace,t)
                delta=np.array(old["ball"])-k;direction=delta/np.linalg.norm(delta)
                row.update(release_kx=k[0],release_ky=k[1],release_vx=v[0],release_vy=v[1],
                           release_closing=float(v@direction),release_lateral=float(v[1]*direction[0]-v[0]*direction[1]))
                if t+1<len(trace):
                    f=trace[t+1]
                    assert f["shot"] and abs(old["dt"]-H)<1e-10
                    b=np.array(f["ball"]); k=np.array(f["keeper"]);v=velocity(trace,t+1)
                    u=(b-old["ball"])/old["dt"]
                    lo,up,static,T,w=B["flight"](k,v,b,u)
                    state=B["status"](lo,up)
                    if outcome=="save":
                        assert state!="impossible"
                        state="feasible"
                    row.update(first_flight_kx=k[0],first_flight_ky=k[1],first_flight_vx=v[0],
                               first_flight_vy=v[1],static_ray_m=static,flight_lower_m=lo,
                               witness_upper_m=up,control_x=w[0],control_y=w[1],witness_seconds=w[2],
                               release_to_goal_s=T+H,flight_certificate=state)
            rows.append(row)
    return opportunities


def paired_summary(rows):
    result=[]
    for stage in ("diagnostic","assessment"):
        for opponent in ("both","direct","dribbling"):
            for keeper in sorted({r["keeper"] for r in rows}):
                cell=[r for r in rows if r["stage"]==stage and r["keeper"]==keeper and
                      (opponent=="both" or r["opponent"]==opponent)]
                for mode in (0,1):
                    group=[r for r in cell if r["mode"]==mode]
                    f=sum(r["opportunity"]=="feasible" for r in group)
                    unknown=sum(r["opportunity"]=="unresolved" for r in group)
                    hits=sum(r["outcome"]=="interception" for r in group)
                    goals=[r for r in group if r["outcome"]=="goal"]
                    c=Counter(r["flight_certificate"] for r in goals)
                    out=dict(stage=stage,opponent=opponent,keeper=keeper,mode=mode,n=len(group),
                             feasible=f,unknown=unknown,interceptions=hits,
                             utilization_lo=hits/(f+unknown) if f+unknown else None,
                             utilization_hi=hits/f if f else None,goals=len(goals),
                             conceded_feasible=c["feasible"],conceded_impossible=c["impossible"],
                             conceded_unknown=len(goals)-c["feasible"]-c["impossible"])
                    for key in ("actual_pre_min_m","release_closing","release_lateral","release_to_goal_s","static_ray_m"):
                        values=[r[key] for r in group if r[key] is not None]
                        out[key+"_median"]=np.median(values) if values else None
                    result.append(out)
    return result


if __name__=="__main__":
    rows=[]
    opp=[r for stage in ("diagnostic","assessment") for r in process(stage,rows)]
    save("opportunities.csv",opp);save("landmarks.csv",rows);save("strata.csv",paired_summary(rows))
    print(Counter((r["stage"],r["status"]) for r in opp))
    print(Counter((r["stage"],r["flight_certificate"]) for r in rows if r["outcome"]=="goal"))
