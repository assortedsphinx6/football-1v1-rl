"""Summarize observed resource use and the registered historical time comparison."""
import csv
from collections import Counter
import json
from pathlib import Path

out=Path(__file__).resolve().parent
root=out.parents[2]
raw=root/"artifacts/d1-temperature-v1"
read=lambda p:json.loads(p.read_bytes())
stopped=(out/"interruption_receipt.json").exists()
clock=read(out/("interruption_receipt.json" if stopped else "invocation.json"))
with (out/"resource_samples.csv").open() as f:
    samples=list(csv.DictReader(f))
sizes=Counter()
for path in raw.rglob("*"):
    if path.is_file():
        label=path.name if path.suffix in (".bin",".f64") else path.suffix
        sizes[label]+=path.stat().st_size
assert sum(sizes.values())==clock["artifact_bytes"]
# Each independent evaluator runs after writing snapshot metadata. Its final ledger write
# brackets source authentication, process initialization, simulator work and output.
envelope=0
for meta in raw.glob("*/snapshot-*.json"):
    if meta.name.count(".")!=1:
        continue
    fresh=meta.with_suffix(".fresh.json")
    latest=fresh if fresh.exists() else meta.with_suffix(".diagnostic.json")
    dt=latest.stat().st_mtime-meta.stat().st_mtime
    assert dt>=0
    envelope+=dt
historical=[read(p) for p in sorted((root/"results/m3_official").glob("sac-s*/run.json"))]
training_steps=clock["training_transitions"] if stopped else 245760
comparison=sum(r["training_seconds"] for r in historical)*training_steps/sum(r["actual_transitions"] for r in historical)
evals=(clock["completed_fresh"]["encounters"]+clock["completed_diagnostic"]["encounters"]) if stopped else 3600
eval_reference=25*evals/3600
reference=comparison+eval_reference
elapsed=clock["last_monitor_seconds"] if stopped else clock["elapsed_s"]
data=dict(artifact_bytes_by_type=dict(sizes),disk_samples=len(samples),
          min_sampled_free_bytes=min(int(r["free_bytes"]) for r in samples),
          max_sampled_raw_bytes=max(int(r["artifact_bytes"]) for r in samples),
          snapshot_to_final_ledger_mtime_s=envelope,
          historical_training_scaled_s=comparison,handoff_eval_reference_scaled_s=eval_reference, elapsed_is_lower_bound=stopped,
          reference_total_s=reference,excess_over_reference_s=elapsed-reference,
          wall_ratio_to_reference=elapsed/reference,
          native_runtime_identification="Historical comparison includes differing seeds, launches, evaluations and system load. No uninstrumented matched run.",
          trace_bytes=sizes["insertions.bin"]+sizes["minibatches.bin"]+sizes["updates.f64"])
(out/"resources.json").write_text(json.dumps(data,indent=2)+"\n")
