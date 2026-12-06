"""Inspect the action-sandbox inputs to the frozen M4 inventory without collecting episodes."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

from football_rl.offline_collect import id_fields
from football_rl.offline_data import ROOT, canonical, config, file_hash, require, schedule
from football_rl.opponents import BANKS


def audit(archive=None):
    frozen = ROOT / "results/m4_dataset"
    inventory = frozen / "inventory.json"
    require(file_hash(inventory) == "7cfe187885ef92feff4e0db0d2cc66febfd2b913aa65cb09696e60c15c84ea9d", "frozen inventory")
    record = json.loads(inventory.read_bytes())
    prefix = "results/m2_action_sandbox.zip/"
    members = {p.removeprefix(prefix): r for p, r in record["sources"].items() if p.startswith(prefix)}
    expanded = ROOT / "results/m2_action_sandbox"
    suffixes = (".json", ".csv.gz", ".json.gz")
    files = {p.relative_to(expanded.parent).as_posix() for p in expanded.rglob("*")
             if p.is_file() and p.name.endswith(suffixes)}
    require(files == members.keys() and len(files) == 25, "expanded member inventory")
    ids = set()
    for name, item in members.items():
        payload = (expanded.parent / name).read_bytes()
        require(sha256(payload).hexdigest() == item["sha256"], name)
        data = gzip.decompress(payload) if name.endswith(".gz") else payload
        if name.endswith(".csv.gz"):
            values = (int(r["scenario_id"]) for r in csv.DictReader(io.StringIO(data.decode())) if r.get("scenario_id"))
        else:
            values = id_fields(json.loads(data))
        train = {sid for sid in values if sid in BANKS["train"]}
        require(len(train) == item["eligible_ids"], f"{name} eligible ID count")
        ids.update(train)
    if archive is not None:
        require(file_hash(archive) == "71d4209bea26682492b9a73e902c02602705d7e418caeca591f5baf09f444800", "historical ZIP container")
        with ZipFile(archive) as z:
            selected = [n for n in z.namelist() if n.startswith("m2_action_sandbox/") and n.endswith(suffixes)]
            require(sorted(selected) == sorted(files), "historical member inventory")
            for name in selected:
                require(sha256(z.read(name)).hexdigest() == members[name]["sha256"], name)
        print("Historical ZIP container and all consumed members match.")
    snapshot = ROOT / "results/m4_preflight/excluded_ids.json.gz"
    require(file_hash(snapshot) == "e30b3b5459326c7e612e939788783f870307c955a6c3962639fc18682bcc1553", "exclusion snapshot")
    excluded = json.loads(gzip.decompress(snapshot.read_bytes()))
    require(excluded == record["ids"] and len(set(excluded)) == 20366 and ids.issubset(excluded), "historical exclusion IDs")
    plan = frozen / "plan.json"
    manifest = frozen / "manifest.json"
    require(file_hash(manifest) == "1486614c9bbe60b0105bcad2685a08fe27615c43ba9ae6ca0fc450ac3128b77b", "dataset manifest")
    require(file_hash(plan) == json.loads(manifest.read_bytes())["provenance"]["plan_sha256"], "frozen plan hash")
    require(canonical(schedule(config(), excluded)) == canonical(json.loads(plan.read_bytes())), "reconstructed plan")
    print(f"{len(files)} expanded members, {len(ids)} distinct eligible member IDs, "
          f"{len(excluded)} frozen exclusion IDs, 300 planned rows match. No collection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="additionally authenticate the historical ZIP container")
    audit(parser.parse_args().archive)
