"""Read saved records and interval endpoints only. No imports from the scientific package."""
import collections
import gzip
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = ROOT.parent
C1 = {"diagnostic": (950000000,950000064), "assessment": (950001000,950001128)}
MOHZAK = "17306369d0039df66e982dbf9d2bd30f32ba7c8f"
OTHER = {"C2 diagnostic": (950010000,950010064), "C2 assessment": (950011000,950011064),
         "D1 diagnostic": (950020000,950020100), "D1 assessment": (950021000,950021100),
         "D1 training": (960000000,970000000), "D2 diagnostic": (950030000,950030100),
         "D2 assessment": (950031000,950031100), "D2 training": (970000000,980000000)}
TOKEN = re.compile(rb"(?<![0-9a-zA-Z_])9_?5_?0(?:_?[0-9]){6}(?![0-9a-zA-Z_])")
SUFFIX = (".json",".jsonl",".csv",".tsv",".py",".yaml",".toml",".txt")
sha = lambda b: hashlib.sha256(b).hexdigest()


def audit():
    inventory = json.loads((ROOT/"results/m4_dataset/inventory.json").read_bytes())
    parts = json.loads((ROOT/"results/m4_dataset/partition.json").read_bytes())
    snapshot = (ROOT/"results/m4_preflight/excluded_ids.json.gz").read_bytes()
    receipt = json.loads((ROOT/"results/m4_preflight/collection.json").read_bytes())
    assert sha(snapshot)==receipt["official_exclusion_snapshot_sha256"]
    assert set(json.loads(gzip.decompress(snapshot))) <= set(inventory["ids"])
    cfg = json.loads((ROOT/"configs/m3_official.json").read_bytes())
    reserved = {**cfg["banks"],**OTHER}
    doc = subprocess.check_output(["git","show",MOHZAK+":results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md"],cwd=ROOT)
    intervals = re.findall(rb"\[(940\d{6}),\s*(940\d{6})\)",doc)
    assert len(set(intervals))==3
    for low,high in sorted(set(intervals)):
        reserved["Mohzak "+low.decode()] = (int(low),int(high))
    def collision(s):
        return any(lo<=s<hi for lo,hi in C1.values())
    assert not any(collision(s) for s in inventory["ids"]+[p[0] for p in parts])
    for label,(lo,hi) in C1.items():
        assert all(max(lo,a)>=min(hi,b) for name,(a,b) in {**C1,**reserved}.items() if name!=label)
    catalog = {}
    families = collections.Counter()
    def inspect(label, raw, family):
        if Path(label).name.startswith("._") or "__MACOSX" in Path(label).parts:
            return
        if label.endswith(".gz"):
            return inspect(label[:-3],gzip.decompress(raw),family)
        if label.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for k in z.namelist():
                    if k.endswith((*SUFFIX,".gz",".zip")):
                        inspect(label+"/"+k,z.read(k),family)
            return
        if not label.endswith(SUFFIX):
            return
        for match in TOKEN.finditer(raw):
            if collision(int(match.group().replace(b"_",b""))):
                raise ValueError("C1 ID in "+label)
        catalog[label]=sha(raw)
        families[family]+=1
    for checkout in ("football-1v1-rl","football-1v1-rl-m3"):
        for area in ("results","artifacts","configs","src","tests"):
            for path in sorted((OWNER/checkout/area).rglob("*")):
                if path.is_file() and path.name.endswith((*SUFFIX,".gz",".zip")):
                    inspect(str(path.relative_to(OWNER)),path.read_bytes(),checkout+"/"+area)
    for path in [OWNER/"independent-ppo-diagnostics-18b8708.zip",*sorted((OWNER/"backups").glob("*/*.zip"))]:
        inspect(str(path.relative_to(OWNER)),path.read_bytes(),"preserved archives")
    return dict(ranges=C1,other_allocations=reserved,historical_records_by_location=families,
                scanned_records=len(catalog), sorted_path_content_index_sha256=sha(json.dumps(catalog,sort_keys=True).encode()),
                historical_source_inventory_entries=len(inventory["sources"]),m4_excluded=len(set(inventory["ids"])),
                m4_dataset_starts=len(parts),m4_inventory_sha256=sha((ROOT/"results/m4_dataset/inventory.json").read_bytes()),
                m4_snapshot_sha256=sha(snapshot),mohzak_reservation_commit=MOHZAK,
                mohzak_handoff_sha256=sha(doc),range_intersections=0,enumerated_id_collisions=0)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,sort_keys=True))
