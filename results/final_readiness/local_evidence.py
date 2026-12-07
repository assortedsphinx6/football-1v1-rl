"""Read historical registry metadata, checkpoint bytes and scheduler events on the M1."""

from pathlib import Path
from hashlib import sha256
import json
import subprocess
from football_rl.research.benchmark import original_checkpoints
from football_rl.research.protocol import file_digest, canonical, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPACE = ROOT.parent
BASE = "869b892b5d899cfd1c017a08e38fdb2bc75be09c"


def build():
    primary = SPACE / "football-1v1-rl"
    record = original_checkpoints(ROOT)
    actors = {}
    for (algo, seed), expected in record.items():
        name = f"{algo}-s{seed}"
        if algo in ("ppo", "sac"):
            f = (
                primary
                / "artifacts/m3-official-v1/official-01"
                / name
                / f"m3-official-v1-{algo}-official-s{seed}.zip"
            )
        else:
            f = ROOT / "results/m4_fits" / name / "checkpoint.pt"
        if file_digest(f) != expected:
            raise ValueError("historical custody " + name)
        actors[name] = dict(bytes=f.stat().st_size, sha256=expected)
    f = ROOT / "results/m4_dataset/transitions.npz"
    frozen = subprocess.check_output(
        [
            "git",
            "-C",
            ROOT,
            "show",
            "27527610ce9f31cf62d5ba95ccd2f526e74a1114:results/m4_dataset/transitions.npz",
        ]
    )
    if digest(frozen) != file_digest(f):
        raise ValueError("historical dataset")
    src = list(HERE.glob("*.py"))
    custody = dict(
        actors=actors,
        frozen_m4_dataset_sha256=file_digest(f),
        new_version_views_available=False,
    )
    historical = SPACE / "coordination/wave2"
    prior = None
    live = set()
    releases = {}
    for i, e in enumerate(sorted((historical / "scheduler/events").glob("*.json")), 1):
        raw = e.read_bytes()
        d = json.loads(raw)
        if e.stem != f"{i:08d}" or d["previous"] != prior:
            raise ValueError("scheduler chain")
        prior = digest(raw)
        if d["kind"] == "acquire":
            live.add(d["claim"])
        if d["kind"] == "release":
            live.remove(d["claim"])
            releases[d["lane"]] = releases.get(d["lane"], 0) + d["elapsed_s"]
    custody.update(
        historical_events=i,
        head_sha256=prior,
        unreleased_claims=sorted(live),
        charged_seconds=releases,
    )
    ranges = set()
    pins = {}
    registry = ROOT / "results/wave2_integration/namespaces.json"

    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k in ("physical_ids", "rng_domains") and isinstance(v, dict):
                    for span in v.values():
                        if (
                            isinstance(span, list)
                            and len(span) == 2
                            and all(type(n) is int for n in span)
                        ):
                            ranges.add(tuple(span))
                walk(v)
        elif isinstance(d, list):
            for x in d:
                walk(x)

    for path in [registry, *sorted((historical / "reservations").rglob("*.json"))]:
        d = json.loads(path.read_bytes())
        walk(d)
        pins[path.relative_to(SPACE).as_posix()] = file_digest(path)
        if path == registry:
            ranges.update(map(tuple, d["namespace_audit"]["ranges"]))
    # Earlier registrations and ranges from accessible refs at the coordinator.
    # Only inspect named allocation/registration JSON; never open encounter banks.
    historical_refs = subprocess.check_output(
        ["git", "-C", ROOT, "rev-list", "--objects", "--all", "--reflog"], text=True
    ).splitlines()
    import re

    ints = re.compile(rb"(?<![\w.])\d[\d_]{6,13}(?![\w.])")
    bounds = re.compile(rb"[\[(]\s*(\d[\d_]{6,13})\s*,\s*(\d[\d_]{6,13})\s*[)\]]")
    checked = set()
    hits = set()
    proposal = json.loads((HERE / "pilot-proposal.json").read_bytes())
    proposed = [
        s
        for h in proposal["hosts"].values()
        for s in (h["physical"] | h["rng"]).values()
    ]
    for row in historical_refs:
        oid, _, name = row.partition(" ")
        if (
            oid in checked
            or not name.endswith(".json")
            or not any(
                w in Path(name).name
                for w in (
                    "allocat",
                    "regist",
                    "namespace",
                    "allowlist",
                    "hold",
                    "reserv",
                )
            )
        ):
            continue
        raw = subprocess.check_output(["git", "-C", ROOT, "cat-file", "blob", oid])
        checked.add(oid)
        for m in ints.finditer(raw):
            n = int(m[0])
            if any(a <= n < b for a, b in proposed):
                hits.add((name, n))
        for m in bounds.finditer(raw):
            l, u = map(int, m.groups())
            if any(a < u and b > l for a, b in proposed):
                hits.add((name, l))
    if hits:
        raise ValueError(f"candidate collision: {sorted(hits)}")
    return custody, dict(
        ranges=sorted(ranges),
        reservation_files=pins,
        scope="central Wave 2 holds and registrations; F1A PROTECTED and RESERVED_SEEDS checked by resources.py; all locally reachable named historical Git allocation/registration/namespace JSON; off-device reservations unknown until R7 review",
        inspected_git_json_blobs=len(checked),
        registry_metadata_digest=digest(canonical(sorted(checked))),
        candidate_matches=sorted(hits),
    )


if __name__ == "__main__":
    for name, obj in zip(("custody", "exclusions"), build()):
        with (HERE / (name + ".json")).open("x") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
