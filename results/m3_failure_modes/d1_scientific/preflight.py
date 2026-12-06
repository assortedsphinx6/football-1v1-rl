"""Read-only checks against the owner-pinned research checkpoint before D1."""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
gates = here.parent
root = gates.parents[1]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
git = lambda *args: subprocess.check_output(["git", *args], cwd=root)
base = "27527610ce9f31cf62d5ba95ccd2f526e74a1114"
head = "ea9313fe829ff8072929d6ed91bd032354653ea1"
todo = "978a013cb26c45bee55a9c22bb989fc0a61fec29"
moh = "08e4280a5cf782e66bd45d0d0e6045d63b7922d4"
assert __debug__ and sys.flags.isolated and git("rev-parse","HEAD").decode().strip() == head
assert git("branch","--show-current").decode().strip() == "research-m3-failure-modes-v1"
assert not git("diff", base, "--", "src", "configs", "tests", "notebooks")
assert not git("diff", "HEAD", "--", "results/m3_failure_modes/gate_d1")
gate = gates/"gate_d1"
seal = sha(gate/"registration.json")
assert seal == "1827824593021abfd1ea7c1cb87d7aa96897207869308a961a7a43e85794db85"
driver = runpy.run_path(str(gate/"run.py"))
driver["checked_sources"]()
assert not driver["ART"].exists()
receipt = read(gates/"fresh_batch/d1_smoke/checks.json")
raw = root/"artifacts/d1-mechanical-v1"
assert read(raw/"checks.json") == receipt and receipt["status"] == "passed"
assert all(sha(raw/k) == v for k,v in receipt["files"].items())
smoke = gates/"controlled_batch/d1_smoke"
assert sha(smoke/"registration.json") == read(gates/"fresh_batch/d1_smoke/invocation.json")["seal"]
assert all(sha(smoke/k)==v for k,v in read(smoke/"registration.json")["sha256"].items())
z = Path(read(gates/"gate_b2/outputs/provenance.json")["official_zip_root"])
paths, hashes = runpy.run_path(str(gates/"gate_c1_v2/run.py"))["authenticate"](z)
alloc = read(smoke/"allocations.json")
own = {tuple(v) for k,v in alloc["other_allocations"].items() if k.startswith("D1 ")}
assert own == {(950020000,950020100),(950021000,950021100),(960000000,970000000)}
other = {tuple(v) for k,v in alloc["other_allocations"].items() if not k.startswith("D1 ")}
other.update(map(tuple,alloc["ranges"].values()))
checklist = git("show",todo+":TODO.md")
for doc in (checklist,git("show",moh+":results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md")):
    other.update((int(a),int(b)) for a,b in re.findall(rb"\[(\d{7,9}),\s*(\d{7,9})\)",doc) if (int(a),int(b)) not in own)
assert all(max(a,c)>=min(b,d) for a,b in own for c,d in other)
free = shutil.disk_usage(root).free
assert free >= 2 * 2**30
data = dict(scientific_base=base, research_head=head, remote_heads_checked_via="git ls-remote --heads origin",
            checklist_commit=todo, checklist_sha256=hashlib.sha256(checklist).hexdigest(), reactive_head=moh,
            driver_seal=seal, members=read(gate/"registration.json")["sha256"], runtime=read(gate/"runtime.json"),
            interpreter=sys.executable, python=sys.version, verified_inputs=len(paths),
            reference_checkpoints={k:v for k,v in hashes.items() if k.startswith("official-01/")},
            mechanical_receipt_sha256=sha(raw/"checks.json"), verified_mechanical_payloads=len(receipt["files"]),
            artifact_path_absent=True, free_bytes=free, storage_budget_reserved_bytes=2*2**30,
            owned_ranges=sorted(own), other_known_ranges=sorted(other), process_check="pgrep -fl showed only VS Code tooling",
            worker_schedule="registered paired barriers, one active CPU worker", fresh_sealed_until="successful driver exit")
with (here/"preflight.json").open("x") as f:
    json.dump(data,f,indent=2)
    f.write("\n")
