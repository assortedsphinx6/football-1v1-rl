"""One explicit assessment launch, with preflight and post-run custody records."""
from pathlib import Path
from importlib.machinery import PathFinder
from importlib.metadata import version
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STAGES = {"gate_c1_v2": ("5b889bced9a2eb9718e84e017dcdcd8e95f0c09c686484c722d6379eb6fba845",950001000),
          "gate_c2": ("daf2c95ee2c3cbe0b408d42560df1133746df52b96cf3108198ead1f3bb81496",950011000)}
stage, = sys.argv[1:]
seal, start = STAGES[stage]
gate = HERE.parent/stage
out = HERE/stage
out.mkdir(exist_ok=False)
n=128 if stage=="gate_c1_v2" else 64
receipt={"gate_c1_v2":"447433f42397bc7a5821fed23c4cd83612d2f8d2aaf422d4c86846ecff80fc19",
         "gate_c2":"900fe607c250f02709ee3c66213665f4d0ad28c7f2befb0436e3e4c8a23f60d6"}[stage]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
assert __debug__ and sys.flags.isolated and sys.version_info[:3]==(3,11,4)
assert sha(gate/"registration.json")==seal
members=read(gate/"registration.json")["sha256"]
assert all(sha(gate/p)==h for p,h in members.items())
api=runpy.run_path(str(gate/"run.py"))
assert api["STAGES"]["assessment"]==(start,start+n)
assert not (api["ART"]/"assessment").exists()
assert sha(api["ART"]/"diagnostic/checks.json")==receipt
assert sha(HERE.parent/"controlled_batch"/stage/"checks.json")==receipt
b2=read(HERE.parent/"gate_b2/outputs/provenance.json")
z=Path(b2["official_zip_root"])
paths,hashes=api["authenticate"](z)
allowed={p.resolve() for p in paths.values()}
sys.path.insert(0,str(ROOT/"src"))
origins={}
for k,p in paths.items():
    for prefix in ("src/football_rl/","site-packages/stable_baselines3/"):
        if k.startswith(prefix) and k.endswith(".py"):
            name=k.split("/",1)[1][:-3].replace("/",".").removesuffix(".__init__")
            parent=None if "." not in name else [str(p.parent.parent if p.name=="__init__.py" else p.parent)]
            spec=PathFinder.find_spec(name,parent)
            assert spec and Path(spec.origin).resolve()==p.resolve(),name
            origins[name]=k
assert len(origins)>0
moh="08e4280a5cf782e66bd45d0d0e6045d63b7922d4"
def blob(name):
    return subprocess.check_output(["git","show",moh+":results/reactive_feint_v1/"+name],cwd=ROOT)
doc=blob("REACTIVE_FEINT_HANDOFF.md")
mech=blob("mechanical_verification.json")
reserved=set((int(a),int(b)) for a,b in re.findall(rb"\[(940\d{6}),\s*(940\d{6})\)",doc))
assert reserved=={(940000000,940000200),(940001000,940001400),(940002000,940002012)}
assert all(940002000<=int(x)<940002012 for x in re.findall(rb'"(?:scenario_id|sid)"\s*:\s*(\d+)',mech))
published=read(HERE.parent/"gate_c2/allocation_update.json")["published_intervals"]
todo=subprocess.check_output(["git","show","495dcc05e3962712524d93ce3343167ab6a1586b:TODO.md"],cwd=ROOT)
published+=list(read(HERE.parent/"controlled_batch/d1_smoke/allocations.json")["ranges"].values())
published+=[(int(a),int(b)) for a,b in re.findall(rb"\[(\d{7,9}),\s*(\d{7,9})\)",todo)]
assert all(max(a,start)>=min(b,start+n) for a,b in published if [a,b]!=[start,start+n])
assert sha(ROOT/"artifacts/c1-aim-rules-v1/diagnostic/pairs.jsonl")=="85af5a4b02d31f9794352be5e8d5ab29fd5bdcb44014718d59f6db8636b1ec83"
assert sha(ROOT/"artifacts/c1-aim-rules-v1/diagnostic/checks.json")=="ce2942e87f8b937555c09b85e6d7ae66569dd9ab5ad6badfb47ff72077dca6f8"
sys.argv=[str(gate/"run.py"),"--released-stage","assessment","--accepted-diagnostic-sha256",receipt,"--official-zips",str(z)]
record=dict(registration=seal,members=members,argv=sys.argv,python=sys.version,versions=b2["versions"],
            authenticated=len(paths),origins=origins,checkpoints={k:v for k,v in hashes.items() if k.startswith("official-01/")},
            mohzak_commit=moh,mechanical_sha256=hashlib.sha256(mech).hexdigest(),mohzak_intervals=sorted(reserved),
            assessment=[start,start+n],predecessor=receipt,todo_sha256=hashlib.sha256(todo).hexdigest())
(out/"preflight.json").write_text(json.dumps(record,indent=2)+"\n")
t=time.monotonic()
try:
    runpy.run_path(sys.argv[0],run_name="__main__")
finally:
    loaded={k:str(Path(v.__file__).resolve()) for k,v in sys.modules.items()
            if k.split(".")[0] in ("football_rl","stable_baselines3") and getattr(v,"__file__",None)}
    torch=sys.modules.get("torch")
    final=dict(elapsed=time.monotonic()-t,modules=len(loaded),all_origins_authenticated=all(Path(p) in allowed for p in loaded.values()),
               threads=[torch.get_num_threads(),torch.get_num_interop_threads()] if torch else [])
    (out/"runtime.json").write_text(json.dumps(final,indent=2)+"\n")
