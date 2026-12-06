"""Reconcile completed D1 witnesses offline without a simulator or model inference."""
import csv
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
GATE = OUT.parent/"gate_d1"
ROOT = OUT.parents[2]/"artifacts/d1-temperature-v1"
sys.path.insert(0, str(GATE))
from trace_d1 import BATCH, INSERT, OUTCOMES, sha_file

STEPS = (0, 10240, 20480, 30720, 40960)
ARMS = ("auto", "auto_0.01")
SEEDS = (101, 102, 103)
read = lambda p: json.loads(p.read_bytes())


def save_rows(name, rows):
    with (OUT/name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    curves, paired, retention, ledgers, primary = [], [], [], [], []
    official = read(ROOT/"analysis.json")
    for seed in SEEDS:
        joint = {}
        for arm in ARMS:
            folder = ROOT/f"{seed}-{arm}"
            previous = set()
            ever = set()
            for bank, step in [("diagnostic", s) for s in STEPS]+[("fresh", 40960)]:
                snapshot = folder/f"snapshot-{step}.pt"
                assert sha_file(snapshot) == read(snapshot.with_suffix(".json"))["sha256"]
                records = read(folder/f"snapshot-{step}.{bank}.json")
                base = 950020000 if bank=="diagnostic" else 950021000
                assert [r[0] for r in records] == list(range(base,base+100))
                assert all(1<=n<=160 and o in OUTCOMES[1:5] for _,n,o in records)
                outcomes = [o for _,_,o in records]
                counts = Counter(outcomes)
                key = dict(seed=seed,arm=arm,bank=bank,step=step)
                for sid,n,o in records:
                    ledgers.append(dict(**key,scenario_id=sid,steps=n,outcome=o))
                curves.append(dict(**key,prevention_pp=100-counts["goal"],
                                   **{o:counts[o] for o in OUTCOMES[1:5]},
                                   encounters=len(records),transitions=sum(n for _,n,_ in records)))
                if bank=="diagnostic":
                    now = {sid for sid,_,o in records if o=="interception"}
                    retention.append(dict(**key,intercepted=len(now),new_ever=len(now-ever),
                                          retained_from_previous=len(now & previous),lost_from_previous=len(previous-now),
                                          distinct_ever=len(ever|now)))
                    previous = now
                    ever |= now
                joint[arm,bank,step] = outcomes
        for bank,step in [(b,s) for a,b,s in joint if a==ARMS[0]]:
            ab = list(zip(joint[ARMS[0],bank,step],joint[ARMS[1],bank,step]))
            counts = Counter(ab)
            for a,b in itertools.product(OUTCOMES[1:5], repeat=2):
                paired.append(dict(seed=seed,bank=bank,step=step,control=a,intervention=b,n=counts[a,b]))
        aucs = []
        declines = []
        for arm in ARMS:
            curve = [100-joint[arm,"diagnostic",s].count("goal") for s in STEPS]
            aucs.append((curve[0]+2*curve[1]+curve[2])/4)
            declines.append(max(0,curve[0]-min(curve[1:3])))
            cell = official["pairs"][str(seed)][arm]
            assert curve == cell["curve_pp"] and aucs[-1]==cell["auc_pp"] and declines[-1]==cell["worst_decline_pp"]
        ab = list(zip(*(joint[arm,"fresh",40960] for arm in ARMS)))
        win = sum(a=="goal" and b!="goal" for a,b in ab)
        loss = sum(a!="goal" and b=="goal" for a,b in ab)
        assert [win,loss] == [official["pairs"][str(seed)][k] for k in ("fresh_gains","fresh_losses")]
        primary.append(dict(seed=seed,control_auc=aucs[0],intervention_auc=aucs[1],
                            gain_pp=aucs[1]-aucs[0],control_worst_decline_pp=declines[0],
                            intervention_worst_decline_pp=declines[1],fresh_gain=win,fresh_loss=loss))
    d = [r["gain_pp"] for r in primary]
    assert np.mean(d)==official["mean_auc_gain_pp"] and (min(d)>0 and np.mean(d)>=5)==official["consistent_rescue"]
    assert len(ledgers)==3600 and sum(r["steps"] for r in ledgers)<=576000
    for file,rows in [("evaluations.csv",ledgers),("trajectories.csv",curves),("paired_outcomes.csv",paired),
                      ("retention.csv",retention),("primary.csv",primary)]:
        save_rows(file,rows)


def mean(x):
    return float(np.mean(x,dtype=np.float64)) if len(x) else None


def mechanisms(seeds=SEEDS):
    phase_stats, exposures, discovery, durations, behavior, timeline = [], [], [], [], [], []
    for seed,arm in itertools.product(seeds,ARMS):
        key = dict(seed=seed,arm=arm)
        folder = ROOT/f"{seed}-{arm}"
        rows = np.fromfile(folder/"insertions.bin",dtype=INSERT)
        updates = np.fromfile(folder/"updates.f64",dtype="<f8").reshape(-1,15)
        batch = np.memmap(folder/"minibatches.bin",mode="r",dtype=BATCH,shape=(40448,64))
        assert (folder/"minibatches.bin").stat().st_size==batch.nbytes
        assert len(rows)==40960 and np.all((rows["sid"]>=960000000)&(rows["sid"]<970000000))
        assert sha_file(folder/"initial.json")==sha_file(ROOT/f"{seed}-{ARMS[0]}"/"initial.json")
        assert hashlib.sha256(rows[:512].tobytes()).hexdigest()==(folder/"warmup.sha256").read_text().strip()
        assert (folder/"warmup.sha256").read_bytes()==(ROOT/f"{seed}-{ARMS[0]}"/"warmup.sha256").read_bytes()
        np.testing.assert_array_equal(updates[:,0],np.arange(1,40449))
        np.testing.assert_array_equal(updates[:,1],np.arange(513,40961))
        np.testing.assert_allclose(updates[:,5],np.exp(updates[:,3]),rtol=1e-6)
        end = np.flatnonzero(rows["done"])
        start = np.r_[0,end[:-1]+1]
        labels = rows["outcome"][end]
        contact = end[labels==1]+1
        terminal_at = np.full(len(rows),len(rows),int)
        final_label = np.zeros(len(rows),int)
        for first,last,label in zip(start,end,labels):
            assert np.all(rows["sid"][first:last+1]==rows["sid"][last])
            terminal_at[first:last+1]=last
            final_label[first:last+1]=label
        eval_counts = [sum(o=="interception" for _,_,o in read(folder/f"snapshot-{s}.diagnostic.json")) for s in STEPS]
        discovery.append(dict(**key,first_training=int(contact[0]) if len(contact) else None,
                              second_training=int(contact[1]) if len(contact)>1 else None,
                              n_training_interceptions=len(contact),training_censor=40960,
                              first_eval=next((s for s,c in zip(STEPS,eval_counts) if c),None),
                              n_checkpoints_with_interception=sum(c>0 for c in eval_counts),eval_censor=40960,
                              complete_episodes=len(end),trailing_rows=len(rows)-end[-1]-1))
        for lo in range(0,len(rows),512):
            hi = lo+512
            x = rows[lo:hi]
            physical = (x["obs"][:,12]==0)&(x["next_obs"][:,12]==0)
            before = x["obs"][physical].astype(float)
            after = x["next_obs"][physical].astype(float)
            line = (before[:,8:10]-before[:,4:6])*[25,12]
            line /= np.maximum(np.linalg.norm(line,axis=1,keepdims=True),1e-12)
            elapsed = (after[:,13]-before[:,13])*8
            valid = elapsed>0
            projection = np.sum((after[:,4:6]-before[:,4:6])*[25,12]*line,axis=1)
            velocity = projection[valid]/elapsed[valid]
            u = updates[max(0,lo-512):max(0,hi-512)]
            timeline.append(dict(**key,after=lo,through=hi,n_pre_release_intervals=len(velocity),
                                 approach_ms=mean(velocity),retreat_share=mean(velocity<0),
                                 pursue_share=mean(velocity>=1),alpha=mean(u[:,5]),entropy=mean(u[:,6]),
                                 alpha_entropy=mean(u[:,5]*u[:,6]),
                                 updates_above_reference=int(np.sum(u[:,5]*u[:,6]>(1-.99)/.99)),
                                 updates=len(u),interceptions=int(np.sum(x["outcome"]==1))))
        for lo,hi in [(0,512),(512,10240),(10240,20480),(20480,30720),(30720,40960)]:
            window = dict(**key,after=lo,through=hi)
            for label in range(1,5):
                idx = (end>=lo)&(end<hi)&(labels==label)
                durations.append(dict(**window,outcome=OUTCOMES[label],n=int(idx.sum()),
                                      mean_steps=mean(end[idx]-start[idx]+1),mean_seconds=mean(rows["next_obs"][end[idx],13]*8)))
            # Current physical velocity toward the ball, on incoming possession rows.
            # Projection uses unnormalized positions in meters and measured velocity in m/s.
            segment = rows[lo:hi]
            obs = segment["obs"][segment["phase"]==0]
            direction = (obs[:,8:10]-obs[:,4:6])*[25,12]
            direction /= np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-12)
            approach = np.sum(direction*obs[:,6:8]*4.5,axis=1)
            behavior.append(dict(**window,pre_shot_rows=len(obs),mean_approach_ms=mean(approach),
                                 fraction_retreat=mean(approach<0),fraction_pursuit_ge_1ms=mean(approach>=1)))
            if not lo:
                continue
            b = batch[lo-512:hi-512]
            u = updates[lo-512:hi-512]
            pos = np.arange(lo+1,hi+1)[:,None]
            slots = b["slot"]
            assert np.all((slots>=0)&(slots<pos)) and np.all(b["age"]==pos-1-slots)
            assert np.array_equal(b["outcome"], rows["outcome"][slots])
            for label in (1,2):
                # Earlier transitions count as successful experience only once the episode has ended.
                # Compare sampled uses with the occupied slots available at the same update.
                eligible = (final_label[slots]==label)&(terminal_at[slots]<pos)
                complete = (labels==label)&(end<hi)
                occupied = int(np.sum(end[complete]+1-start[complete]))
                expo = dict(**window,success=OUTCOMES[label],slots_at_endpoint=occupied,buffer_size=hi,
                            samples=b.size,terminal_uses=int((b["outcome"]==label).sum()),
                            prior_row_uses=int((eligible&(b["done"]==0)).sum()),mean_age=mean(b["age"][eligible]))
                resident = (final_label[:hi]==label)&(terminal_at[:hi]<hi)
                assert int(resident.sum())==occupied
                expo["occupied_fraction"]=occupied/hi
                expo["mean_resident_age"]=mean(hi-1-np.flatnonzero(resident))
                expo["resident_terminal_rows"]=int(complete.sum())
                expo["prior_uses_before_episode_completion"]=int(np.sum((final_label[slots]==label)&~eligible))
                expo["mean_prior_age"]=mean(b["age"][eligible&(b["done"]==0)])
                expo["mean_terminal_age"]=mean(b["age"][b["outcome"]==label])
                # Expected exposure under uniform replay over the evolving buffer.
                adds=np.zeros(hi+1,dtype=int)
                np.add.at(adds,end[complete]+1,end[complete]-start[complete]+1)
                expo["expected_uses_uniform"]=float(np.sum(64*np.cumsum(adds)[lo+1:]/pos[:,0]))
                exposures.append(expo)
            for phase in (0,1):
                mask = b["phase"]==phase
                x = b[mask]
                alpha = np.broadcast_to(u[:,5,None],b.shape)[mask]
                phase_stats.append(dict(**window,incoming_phase=phase,n=x.size,alpha=mean(alpha),
                    neg_log_pi=mean(-x["log_pi"]),next_neg_log_pi=mean(-x["next_log_pi"]),
                    actor_entropy_term=mean(x["alpha_log_pi"]),actor_q_term=mean(-x["min_q_pi"]),
                    actor_loss=mean(x["alpha_log_pi"]-x["min_q_pi"]),next_entropy_bonus=mean(x["next_entropy_bonus"]),
                    masked_discounted_entropy=mean(.99*(1-x["done"])*x["next_entropy_bonus"]),
                    raw_next_soft_q=mean(x["target_min_q"]+x["next_entropy_bonus"]),
                    masked_bootstrap=mean(x["bootstrap"]),reward=mean(x["reward"]),soft_target=mean(x["y"]),
                    critic_loss=mean(.5*(x["td1"]**2+x["td2"]**2)),mu_x=mean(x["mu"][:,0]),
                    mu_y=mean(x["mu"][:,1]),sigma_x=mean(np.exp(x["log_std"][:,0])),
                    sigma_y=mean(np.exp(x["log_std"][:,1])),actor_delta_l2_per_update=mean(u[:,12]),
                    alpha_first=float(u[0,5]),alpha_last=float(u[-1,5])))
    for filename, values in [("phase_objectives.csv",phase_stats),("replay_exposure.csv",exposures),
                            ("discovery.csv",discovery),("duration.csv",durations),("pursuit.csv",behavior),("timeline.csv",timeline)]:
        save_rows(filename,values)


if __name__=="__main__":
    assert read(OUT/"invocation.json")["exit_code"]==0 and not (ROOT/"stopped.json").exists()
    evaluate()
    mechanisms()
    inventory = sorted(p for p in ROOT.rglob("*") if p.is_file())
    save_rows("artifact_manifest.csv",[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,
                                            sha256=sha_file(p)) for p in inventory])
    (OUT/"registered_analysis.json").write_bytes((ROOT/"analysis.json").read_bytes())
