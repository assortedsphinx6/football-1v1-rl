"""Offline reconciliation of the interrupted invocation. Fresh ledgers supply counts only."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from reconcile import ARMS, ROOT, OUT, STEPS, mechanisms, read, save_rows, sha_file
from analysis_d1 import early
from snapshot_audit import audit

seeds=(101,102)
assert not (ROOT/"analysis.json").exists() and not (OUT/"invocation.json").exists()
assert sorted(p.name for p in ROOT.iterdir())==sorted(f"{s}-{a}" for s in seeds for a in ARMS)
curves,contrasts,retention,paired=[],[],[],[]
diags=Counter()
fresh=Counter()
for seed in seeds:
    aucs=[]
    both={}
    for arm in ARMS:
        folder=ROOT/f"{seed}-{arm}"
        prev=set()
        seen=set()
        curve=[]
        ledger=folder/"snapshot-40960.fresh.json"
        if ledger.exists():
            # Extract only the two numeric columns; publish no fresh outcome labels.
            ids_steps=re.findall(rb'\[\s*(950021\d{3}),\s*(\d+),',ledger.read_bytes())
            assert [int(i) for i,n in ids_steps]==list(range(950021000,950021100))
            assert all(1<=int(n)<=160 for i,n in ids_steps)
            fresh.update(encounters=len(ids_steps),steps=sum(int(n) for i,n in ids_steps))
        for step in STEPS:
            data=read(folder/f"snapshot-{step}.diagnostic.json")
            assert [i for i,n,o in data]==list(range(950020000,950020100))
            assert all(1<=n<=160 and o in ("goal","save","interception","miss") for i,n,o in data)
            c=Counter(o for i,n,o in data)
            p=100-c["goal"]
            curve.append(p)
            diags.update(encounters=len(data),steps=sum(n for i,n,o in data))
            curves.append(dict(seed=seed,arm=arm,step=step,prevention_pp=p,
                               **{o:c[o] for o in ("interception","save","goal","miss")}))
            now={i for i,n,o in data if o=="interception"}
            retention.append(dict(seed=seed,arm=arm,step=step,new_ever=len(now-seen),
                                  retained_from_previous=len(now&prev),lost_from_previous=len(prev-now),
                                  distinct_ever=len(seen|now)))
            prev=now
            seen|=now
            both[arm,step]=[o for i,n,o in data]
        aucs.append(early(curve))
    contrasts.append(dict(seed=seed,control_auc=aucs[0][0],intervention_auc=aucs[1][0],
                          gain_pp=aucs[1][0]-aucs[0][0],control_worst_decline=aucs[0][1],
                          intervention_worst_decline=aucs[1][1]))
    for step in STEPS:
        cross=Counter(zip(both[ARMS[0],step],both[ARMS[1],step]))
        for (a,b),n in sorted(cross.items()):
            paired.append(dict(seed=seed,step=step,control=a,intervention=b,encounters=n))
for name,table in [("diagnostic_trajectories.csv",curves),("partial_auc.csv",contrasts),
                   ("diagnostic_retention.csv",retention),("diagnostic_discordances.csv",paired)]:
    save_rows(name,table)
paths=sorted(p for p in ROOT.rglob("*") if p.is_file())
manifest=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha_file(p)) for p in paths]
save_rows("artifact_manifest.csv",manifest)
with (OUT/"resource_samples.csv").open() as f:
    resource=list(csv.DictReader(f))
receipt=dict(status="stopped; external interruption observed",native_exit_code=None,
             native_stop_receipt_present=(ROOT/"stopped.json").exists(),driver_analysis_present=False,
             observed_full_training_cells=4,documented_completed_cells=3,training_transitions=163840,
             warmup_transitions=2048,updates_per_optimizer=161792,sampled_rows=161792*64,
             completed_diagnostic=dict(diags),completed_fresh=dict(fresh),
             incomplete_stage="102-auto_0.01 terminal fresh evaluation / final isolation barrier",
             unknown_additional_fresh_encounters=[0,100],unknown_additional_fresh_steps=[0,16000],
             last_monitor_seconds=float(resource[-1]["elapsed_seconds"]),
             min_sampled_free_bytes=min(int(r["free_bytes"]) for r in resource),
             artifact_bytes=sum(x["bytes"] for x in manifest),artifact_files=len(paths),
             training_witness_bytes=sum(x["bytes"] for x in manifest if x["path"].endswith((".bin",".f64"))),
             manifest_sha256=sha_file(OUT/"artifact_manifest.csv"),fresh_scientific_readout=False,
             primary_decision=None,retries=0)
(OUT/"interruption_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
audit(seeds)
mechanisms(seeds)
