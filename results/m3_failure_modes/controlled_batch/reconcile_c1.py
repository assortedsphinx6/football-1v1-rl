"""Read-only comparison of the two diagnostic ledgers and independent v1 tables."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from shutil import copyfile

here=Path(__file__).resolve().parent
root=here.parents[2]
out=here/"gate_c1_v2"
old=root/"artifacts/c1-aim-rules-v1/diagnostic"
new=root/"artifacts/c1-aim-rules-v2/diagnostic"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return list(csv.DictReader(p.read_text().splitlines()))
checks=read(new/"checks.json")
assert checks["status"]=="passed" and checks["counts"]==dict(completed=1024,resets=1024,steps=42495)
assert checks["prior_seconds"]==read(old/"checks.json")["seconds"]
assert checks["seconds"]+checks["prior_seconds"]<1800
expected={k:read(root/"results/m3_official"/k/"run.json")["reloaded_parameters_sha256"]
          for k in [f"{a}-s{i}" for a in ("ppo","sac") for i in range(3)]}
assert checks["initial_state_sha256"]==checks["final_state_sha256"]==expected
assert all(sha(new/name)==h for name,h in checks["outputs"].items())
assert sha(old/"checks.json")=="ce2942e87f8b937555c09b85e6d7ae66569dd9ab5ad6badfb47ff72077dca6f8"
assert (old/"pairs.jsonl").read_bytes()==(new/"pairs.jsonl").read_bytes()
ledger=[json.loads(x) for x in (new/"pairs.jsonl").read_text().splitlines()]
assert len(ledger)==512 and len({(r["keeper"],r["scenario_id"]) for r in ledger})==512
summary=read(new/"summary.json")
prev=here.parent/"gate_c1/diagnostic"
for r in rows(prev/"contrasts.csv"):
    s=summary[r["keeper"]]
    for k in ("gain","loss","both_prevent","both_goal"):
        assert s[k]==int(r[k])
    assert s["paired_delta_pp"]==float(r["delta_pp"])
    assert s["ci95_pp"]==[float(r["lower_pp"]),float(r["upper_pp"])]
for r in rows(prev/"outcomes.csv"):
    arm=r["arm"]
    selected=[x["arms"][arm] for x in ledger if x["keeper"]==r["keeper"]]
    counts=Counter(x["outcome"] for x in selected)
    s=summary[r["keeper"]]["arms"][arm]
    assert all(counts[k]==int(r[k])==v for k,v in s["counts"].items())
    assert sum(x["steps"] for x in selected)==int(r["steps"])
    assert (counts["interception"]+counts["save"]+counts["miss"])/64==s["prevention"]==float(r["prevention"])
    assert s["shots"]==int(r["released"]) and s["conditional_save"]==counts["save"]/s["shots"]
for n in ("checks.json","summary.json"):
    copyfile(new/n,out/n)
result=dict(byte_identical_ledgers=True,sha256=sha(new/"pairs.jsonl"),pairs=512,
    identical_fields=list(ledger[0]),identical_arm_fields=list(ledger[0]["arms"]["direct"]),
    release_witness="Incoming release observation hash and step; no separate full release-state hash is stored.",
    v1_stopped_receipt=sha(old/"checks.json"),v2_passing_receipt=sha(new/"checks.json"),
    paired_contrasts_checked=8,prevention_decompositions_checked=16,
    cumulative=dict(encounters=2048,transitions=84990,seconds=checks["seconds"]+checks["prior_seconds"]))
(out/"reconciliation.json").write_text(json.dumps(result,indent=2)+"\n")
