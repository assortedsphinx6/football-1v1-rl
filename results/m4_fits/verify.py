"""Read-only reconciliation; --seal creates a new complete-set manifest after all checks."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from football_rl.offline_data import array_hash,config,file_hash,load_frozen,write_json
from football_rl.offline_learning import Learner,tensor_hash
from execute import MAN

P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def finite(obj):
    if isinstance(obj,dict):return all(map(finite,obj.values()))
    if isinstance(obj,(tuple,list)):return all(map(finite,obj))
    if isinstance(obj,(int,float)):return np.isfinite(obj)
    if isinstance(obj,torch.Tensor):return bool(torch.isfinite(obj).all())
    return True

def verify():
    torch.set_num_threads(1)
    d,m=load_frozen(P.parent/"m4_dataset",MAN)
    c=config()["learning"]
    train=np.flatnonzero(d["split"]==0)
    inventory={}
    for seed in range(3):
        rng=np.random.Generator(np.random.PCG64(48200+seed))
        idx=rng.choice(train,(5000,128),replace=True)
        assert not d["split"][idx].any()
        expected=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
        start=tensor_hash(Learner("bc",seed,c).actor)
        for method in ["bc","iql"]:
            name=f"{method}-s{seed}"
            folder=P/name
            run=read(folder/"run.json")
            receipt=read(folder/"isolation.json")
            assert receipt["name"]==name and len(receipt["calls"])>=15 and not any(receipt["calls"].values())
            model=Learner(method,seed,c)
            assert run["initial_actor_sha256"]==start==tensor_hash(model.actor)
            assert run["row_indices_sha256"]==expected and run["updates"]==5000
            assert run["dataset_before"]==run["dataset_after"]==m["array_sha256"] and run["partition_hashes"]==m["partition_hashes"]
            assert run["method"]==method and run["seed"]==seed and run["kind"]=="official" and run["device"]=="cpu" and run["torch_threads"]==1
            ck=folder/"checkpoint.pt"
            assert file_hash(ck)==run["checkpoint_sha256"] and file_hash(folder/"diagnostics.json")==run["diagnostics_sha256"]
            saved=torch.load(ck,weights_only=True,map_location="cpu")
            assert saved["method"]==method and saved["seed"]==seed and saved["kind"]=="official"
            assert saved["manifest_sha256"]==run["manifest_sha256"]==MAN and saved["config_sha256"]==run["config_sha256"]==m["config_sha256"]
            assert finite(saved)
            model.load_state_dict(saved["state"])
            assert tensor_hash(model)==run["final_model_sha256"] and tensor_hash(model.actor)==run["final_actor_sha256"]
            for key,opt in model.optimizers.items():
                state=saved["optimizers"][key]
                opt.load_state_dict(state)
                assert len(opt.state)==sum(len(g["params"]) for g in opt.param_groups)
            assert model.counters()==run["counters"]==dict.fromkeys(model.optimizers,5000)
            with torch.no_grad(): a=model.actor(torch.tensor(d["obs"])).numpy()
            assert run["reload_equal_actions"]==len(a)==11433 and np.max(abs(a))<=1 and array_hash({"action":a})==run["prediction_sha256"]
            logs=read(folder/"diagnostics.json")
            assert finite(logs) and [(x["update"],x["partition"]) for x in logs]==[(u,p) for u in range(0,5001,500) for p in ["train","validation"]]
            for x in logs:
                mask=d["split"]==int(x["partition"]=="validation")
                counts={"all":int(mask.sum())}
                for b,label in enumerate(["greedy","rush","angle","random"]):
                    for phase in [0,1]:
                        n=int((mask&(d["behavior"]==b)&(d["obs"][:,12]==phase)).sum())
                        if n:counts[f"{label}/phase{phase}"]=n
                assert counts=={k:v["rows"] for k,v in x["groups"].items()}
            inventory[name]={p.name:dict(bytes=p.stat().st_size,sha256=file_hash(p)) for p in sorted(folder.iterdir()) if p.is_file()}
    return dict(manifest_sha256=MAN,config_sha256=m["config_sha256"],dataset_array_sha256=m["array_sha256"],runs=inventory,
                evidence={n:file_hash(P/n) for n in ["execute.py","verify.py","diagnostics.csv","verification.md"]})

if __name__=="__main__":
    result=verify()
    if sys.argv[1:]==["--seal"]:write_json(P/"set.json",result)
    else:assert result==read(P/"set.json")
