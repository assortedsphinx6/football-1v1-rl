"""Read-only reconciliation; optional --export writes derived evidence in a fresh location."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
METHODS=["bc","iql"]
NAMES=[f"{m}-s{s}" for m in METHODS for s in range(3)]
WEIGHTS={"greedy":.4,"rush":.2,"angle":.2,"random":.2}
OPPS=["iid","direct","dribbling","adaptive"]
def subset(df,o):
    return df[df.bank=="final_id"] if o=="iid" else df[df.opponent_id==o]

def outcomes(g):
    c=Counter(g.outcome)
    shots=g.shot & ~g.truncated
    resolved=len(g)-c["truncated"]
    return dict(episodes=len(g),steps=int(g.steps.sum()),mean_length=g.steps.mean(),
                goals=c["goal"],saves=c["save"],interceptions=c["interception"],misses=c["miss"],truncations=c["truncated"],
                resolved=resolved,resolved_shots=int(shots.sum()),prevention=(resolved-c["goal"])/resolved if resolved else np.nan,
                conditional_save=c["save"]/shots.sum() if shots.any() else np.nan,
                mean_return=g.loc[~g.truncated,"base_reward"].mean())

def interval(diff,opp):
    iid=diff[diff.index<930000000]
    groups={"iid":[iid[iid.index%2==0],iid[iid.index%2==1]],"direct":[iid[iid.index%2==0]],
            "dribbling":[iid[iid.index%2==1]],"adaptive":[diff[diff.index>=930000000]]}[opp]
    assert all(len(g)==500 and np.isfinite(g).all() for g in groups)
    mean=np.mean([g.mean() for g in groups])*100
    se=np.sqrt(sum(g.var(ddof=1)/len(g) for g in groups))*100/len(groups)
    return dict(delta_pp=mean,lower95_pp=mean-1.96*se,upper95_pp=mean+1.96*se)

def ledger(path,digest):
    raw=gzip.decompress(path.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==digest
    return pd.read_csv(io.BytesIO(raw))

def analyze():
    m=json.loads((P/"evaluation.json").read_text())
    for file,h in {**m["source"],**m["inputs"]}.items():
        path=P.parents[1]/file
        if path.exists() or not file.startswith("artifacts/"):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h,file
    df=ledger(P/"episodes.csv.gz",m["ledger_sha256"])
    old=ledger(P.parent/"m3_final/episodes.csv.gz","1500a863a3db60d7b9bc6ca73514ff56e5b8c115d7e2170dade9c3397d844055")
    assert len(df)==9000 and set(df.policy)==set(NAMES) and not df.duplicated(["policy","scenario_id"]).any()
    assert not any(m["forbidden_calls"].values())
    assert df.outcome.isin(["goal","save","interception","miss","truncated"]).all()
    assert df.truncated.eq(df.outcome=="truncated").all() and df.terminated.eq(~df.truncated).all()
    assert df.base_reward.eq(df.outcome.map(dict(goal=-1,save=1,interception=1,miss=1,truncated=0))).all()
    assert df[df.outcome.isin(["save","goal"])].shot.all() and not df[df.outcome=="interception"].shot.any()
    assert np.isfinite(df[["ball_x","ball_y","keeper_distance","time","event_fraction"]]).all().all()
    assert df.steps.between(1,160).all() and df.event_fraction.between(0,1).all()
    assert np.allclose(df.time,(df.steps-1+df.event_fraction)*.05,atol=1e-9)
    digest=hashlib.sha256()
    for r in df.itertuples():
        digest.update(json.dumps([r.policy,r.scenario_id,r.steps,r.base_reward,r.terminated,r.truncated,r.outcome]).encode())
    assert digest.hexdigest()==m["terminal_witness"]
    for name in NAMES:
        for bank,ids in [("final_id",range(920000000,920001000)),("held_out",range(930000000,930000500))]:
            s=df[(df.policy==name)&(df.bank==bank)]
            assert s.scenario_id.tolist()==list(ids)
            assert s.opponent_id.eq("adaptive" if bank=="held_out" else np.where(s.scenario_id%2,"dribbling","direct")).all()
            assert m["interaction_counts"][f"{name}/{bank}/resets"]==len(s)
            assert m["interaction_counts"][f"{name}/{bank}/steps"]==s.steps.sum()
    allrows=pd.concat([df,old])
    stats=pd.DataFrame([dict(policy=name,opponent=o,**outcomes(subset(g,o))) for name,g in allrows.groupby("policy") for o in OPPS])
    if allrows.truncated.any():
        raise ValueError(f"Review missing outcomes before contrasts: {stats[stats.truncations>0]}")
    wide=allrows.assign(success=allrows.outcome!="goal").pivot(index="scenario_id",columns="policy",values="success").astype(float)
    wide["mixture"]=sum(w*wide[k] for k,w in WEIGHTS.items())
    pairs=[]
    for n in NAMES:
        seed=n[-1]
        for ref in [*WEIGHTS,"stationary","mixture","ppo-s"+seed,"sac-s"+seed]+(["bc-s"+seed] if n.startswith("iql") else []):
            pairs.extend(dict(policy=n,reference=ref,opponent=o,**interval(wide[n]-wide[ref],o)) for o in OPPS)
    delta=sum(wide[f"iql-s{s}"]-wide[f"bc-s{s}"] for s in range(3))/3
    pairs.extend(dict(policy="iql-mean",reference="bc-mean",opponent=o,**interval(delta,o)) for o in OPPS)
    learned=stats[stats.policy.isin(NAMES)].copy()
    learned["method"]=learned.policy.str.split("-").str[0]
    gaps=learned.pivot(index="policy",columns="opponent",values="prevention")
    gaps["iid_minus_adaptive_pp"]=100*(gaps.iid-gaps.adaptive)
    sums=learned.groupby(["method","opponent"])[["prevention","conditional_save","mean_return","mean_length","saves","interceptions"]].agg(["mean","std"])
    sums.columns=["_".join(c) for c in sums.columns]
    mix=[]
    for o in OPPS:
        group=stats[stats.opponent==o].set_index("policy")
        mix.append(dict(opponent=o,expected_prevention=sum(w*group.loc[k,"prevention"] for k,w in WEIGHTS.items())))
    return dict(outcomes=stats,seed_summary=sums.reset_index(),paired=pd.DataFrame(pairs),gaps=gaps.reset_index(),mixture=pd.DataFrame(mix))

def figures(t,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stats=t["outcomes"].set_index(["policy","opponent"])
    fig,ax=plt.subplots(figsize=(7,4.3))
    for i,o in enumerate(OPPS):
        for m,offset,color in [("bc",-.14,"#27658a"),("iql",.14,"#bd6530")]:
            y=[100*stats.loc[(f"{m}-s{s}",o),"prevention"] for s in range(3)]
            ax.scatter(i+offset+np.array([-.035,0,.035]),y,color=color,label=m.upper() if i==0 else None)
        ax.plot([i-.24,i+.24],[100*t["mixture"].set_index("opponent").loc[o,"expected_prevention"]]*2,color="black",ls="--",label="Expected demonstrator mixture" if i==0 else None)
    ax.set(xticks=range(4),xticklabels=["IID","Direct","Dribbling","Adaptive"],ylabel="Goal prevention (%)");ax.legend();fig.tight_layout();fig.savefig(out/"prevention.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(8,4))
    for ax,o in zip(axes,["iid","adaptive"]):
        g=stats.xs(o,level="opponent").loc[NAMES]
        bottom=np.zeros(len(g))
        for col,color in [("saves","#387ca1"),("interceptions","#65a37d"),("misses","#a58cbe"),("goals","#cc8058")]:
            height=100*g[col]/g.episodes
            ax.bar(range(6),height,bottom=bottom,label=col,color=color);bottom+=height.to_numpy()
        ax.set(xticks=range(6),xticklabels=NAMES,title=o.upper());ax.tick_params(axis="x",rotation=45)
    axes[0].set_ylabel("Encounters (%)");axes[1].legend(loc="upper left",bbox_to_anchor=(1,1));fig.tight_layout();fig.savefig(out/"outcomes.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    tables=analyze()
    for name,t in tables.items():
        dest=P/(name+".csv")
        if args.export:
            with dest.open("x") as f:t.to_csv(f,index=False)
        else:pd.testing.assert_frame_equal(t.rename_axis(None,axis=1),pd.read_csv(dest),check_dtype=False)
    if args.export:figures(tables,P)
