"""Read packed smoke traces without importing a learner or opening snapshots."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

out=Path(__file__).resolve().parent
root=out.parents[3]
raw=root/"artifacts/d1-mechanical-v1"
source=out.parents[1]/"gate_d1/trace_d1.py"
dtypes={"np":np}
for node in ast.parse(source.read_bytes()).body:
    if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","") in ("INSERT","BATCH"):
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),dtypes)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((raw/"checks.json").read_bytes())
assert r["status"]=="passed" and r["training_transitions"]==1026 and r["eval_steps"]==138
assert all(sha(raw/k)==h for k,h in r["files"].items())
assert sum((raw/k).stat().st_size for k in r["files"])==r["payload_bytes"]
arms={}
for arm in ("auto","auto_0.01"):
    p=raw/arm
    ins=np.fromfile(p/"insertions.bin",dtype=dtypes["INSERT"])
    batch=np.fromfile(p/"minibatches.bin",dtype=dtypes["BATCH"])
    u=np.fromfile(p/"updates.f64",dtype="<f8")
    v=json.loads((p/"verified.json").read_bytes())
    assert len(ins)==513 and len(batch)==64 and list(batch["slot"])==v["slots"]
    assert ((ins["sid"]>=950040000)&(ins["sid"]<950041024)).all()
    assert all(set(steps)=={1} for steps in v["adam_steps"])
    picked=ins[batch["slot"]]
    np.testing.assert_array_equal(picked["reward"],batch["reward"])
    np.testing.assert_allclose(batch["reward"]+(1-batch["done"])*.99*(batch["target_min_q"]-u[5]*batch["next_log_pi"]),batch["y"],atol=1e-5)
    np.testing.assert_allclose([(-batch["log_pi"]).mean(),-u[3]*(batch["log_pi"]-2).mean(),
        .5*((batch["q1"]-batch["y"])**2+(batch["q2"]-batch["y"])**2).mean(),
        (u[5]*batch["log_pi"]-batch["min_q_pi"]).mean()],u[6:10],atol=1e-5)
    assert sha(p/"snapshot.pt")==v["snapshot"]
    h=hashlib.sha256(ins[:512].tobytes()).hexdigest()
    assert h==(p/"warmup.sha256").read_text().strip()
    arms[arm]=dict(warmup=h,slots=v["slots"],adam_steps=v["adam_steps"],snapshot=v["snapshot"],
                   eval=json.loads((p/"evaluation.json").read_bytes()),pre_alpha=u[5],post_log_alpha=u[4],
                   entropy_nats=u[6],temperature_loss=u[7],critic_loss=u[8],actor_loss=u[9])
assert arms["auto"]["warmup"]==arms["auto_0.01"]["warmup"] and arms["auto"]["slots"]==arms["auto_0.01"]["slots"]
(out/"readback.json").write_text(json.dumps(arms,indent=2)+"\n")
shutil.copyfile(raw/"checks.json",out/"checks.json")
