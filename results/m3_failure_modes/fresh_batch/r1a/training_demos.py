"""Conservative reset-opportunity readback on frozen M4 training demonstrations."""
import csv
import hashlib
import json
from pathlib import Path
import runpy
import numpy as np

here=Path(__file__).resolve().parent
d=here.parents[2]/"m4_dataset"
bounds=runpy.run_path(str(here/"bounds.py"))
manifest={r["name"]:r["sha256"] for r in json.loads((d/"files.json").read_bytes())}
for n in ("transitions.npz","episodes.json"):
    assert hashlib.sha256((d/n).read_bytes()).hexdigest()==manifest[n]
x=np.load(d/"transitions.npz",allow_pickle=False)
episodes=[r for r in json.loads((d/"episodes.json").read_bytes()) if r["split"]=="train"]
scale=np.array([25.,12.])
records=[]
for sid in sorted({e["scenario_id"] for e in episodes}):
    peers=[e for e in episodes if e["scenario_id"]==sid]
    paths=[];observed=False
    for e in peers:
        ix=(x["split"]==0)&(x["episode"]==e["episode"])
        incoming=x["obs"][ix]
        seq=incoming[incoming[:,12]==0,8:10].astype(float)*scale
        if e["outcome"]=="interception":
            observed=True
        else:
            paths.append(seq)
    lower=upper=None
    if paths:
        assert all(np.array_equal(path,paths[0]) for path in paths)
        lower,upper,_,_=bounds["possession"](paths[0])
        # Float32 normalized positions in [-1,1]; max physical L2 quantization
        # error is below 2e-6 m. Include a wider margin on both distance bounds.
        lower=max(0.,lower-1e-5);upper+=1e-5
        cls=bounds["status"](lower,upper)
    else:
        cls="unresolved"
    if observed:
        assert cls!="impossible"
        cls="feasible"
    records.append(dict(id=sid,opponent=peers[0]["opponent"],trajectories=len(peers),
        complete_possession=bool(paths),observed_interception=observed,lower_m=lower,upper_m=upper,status=cls))
with (here/"training_opportunities.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n");w.writeheader();w.writerows(records)
