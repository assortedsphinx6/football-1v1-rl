"""Independent, saved-byte checks. Neither public verifier grants execution.

Resource inputs and returned artifacts use checkout as the custody root. Receipt
inputs use F1_CUSTODY_ROOT (or cwd); the R6 supervisor pin is supplied separately.
"""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from football_rl.research.benchmark import sha
from football_rl.research.final_contract import (
    Artifact,
    Episode,
    check_resource_receipt,
    inventory,
)
from football_rl.research.lifecycle import write_new
from football_rl.research.protocol import (
    canonical,
    digest,
    fields,
    file_digest,
    integer,
    safe_path,
)
from football_rl.research.reservations import PROTECTED, RESERVED_SEEDS

from .claims import checked_spans, require

BASE = "869b892b5d899cfd1c017a08e38fdb2bc75be09c"
REVIEWED_JOIN = "f315a946a2c4420d545b60ec104a2b08eb092757"
DESIGN = "configs/final_integration_v1.json"
LATENTS = (
    "start_x",
    "start_y",
    "dribble_speed",
    "shot_speed",
    "release_distance",
    "target_y",
)
OPTIMIZERS = (
    "supervised_updates",
    "ppo_joint_updates",
    "actor_updates",
    "joint_critic_updates",
    "value_updates",
    "temperature_updates",
)
STEPS = {
    "training": "train_steps",
    "diagnostic": "diagnostic_steps",
    "assessment": "assessment_steps",
    "collection": "collection_steps",
}


def read(ref, root):
    return json.loads(ref.verified_path(root).read_bytes())


def publish(root, kind, data):
    # Identical readbacks have identical paths. A different observation always gets new custody.
    raw = canonical(data)
    path = f"artifacts/final-readiness/{kind}-{digest(raw)}.json"
    target = safe_path(root, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_new(target, data)
    except FileExistsError:
        require(target.read_bytes() == raw, "occupied readback")
    return Artifact(path, digest(raw))


def checked_source(root, commit, files):
    require(
        len(commit) == 40
        and subprocess.check_output(
            ["git", "-C", root, "rev-parse", commit + "^{commit}"], text=True
        ).strip()
        == commit,
        "full source pin",
    )
    # Registrations can pin the whole scientific tree. Verify all Git identities
    # with one tree read, then stream each working file once.
    raw_tree = subprocess.check_output(["git", "-C", root, "ls-tree", "-rz", commit])
    tree = {}
    for entry in raw_tree.split(b"\0"):
        if entry:
            head, name = entry.split(b"\t", 1)
            mode, kind, oid = head.decode().split()
            if kind == "blob" and mode in ("100644", "100755"):
                tree[name.decode()] = oid
    for name, expected in files.items():
        path = safe_path(root, Artifact(name, expected).path)
        oid = tree.get(name)
        require(oid is not None, "missing Git file: " + name)
        git_hash = hashlib.new("sha1" if len(oid) == 40 else "sha256")
        git_hash.update(f"blob {path.stat().st_size}\0".encode())
        raw = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                raw.update(block)
                git_hash.update(block)
        require(
            raw.hexdigest() == expected and git_hash.hexdigest() == oid,
            "source differs from pinned Git blob: " + name,
        )


def checked_contract(root, spec):
    """Keep the original F1A snapshot verifiable; an override needs this exact reviewed join."""
    base_files = spec["contract_files"]
    join = spec.get("joined_source")
    if join is None:
        checked_source(root, BASE, base_files)
        return
    require(join["commit"] == REVIEWED_JOIN, "unreviewed joined source")

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args])

    head = git("rev-parse", "HEAD").decode().strip()
    require(
        git("merge-base", REVIEWED_JOIN, head).decode().strip() == REVIEWED_JOIN,
        "joined checkout ancestry",
    )
    guarded = sorted(set(base_files) | {"src", "configs", "pyproject.toml"})
    require(
        not git("diff", "--name-only", REVIEWED_JOIN, head, "--", *guarded),
        "joined descendant changes reviewed source",
    )
    actual_changes = {}
    for path, h in base_files.items():
        require(
            digest(git("show", BASE + ":" + path)) == h, "original contract Git blob"
        )
        live = digest(git("show", REVIEWED_JOIN + ":" + path))
        if live != h:
            actual_changes[path] = live
    require(
        set(actual_changes)
        == {
            "docs/research/final_integration_contract.md",
            "src/football_rl/research/final_assessment.py",
            "src/football_rl/research/lifecycle.py",
        }
        and actual_changes == join["overrides"],
        "unreviewed contract override",
    )
    changed = (
        git(
            "diff",
            "--name-only",
            BASE,
            REVIEWED_JOIN,
            "--",
            "src",
            "configs",
            "pyproject.toml",
        )
        .decode()
        .splitlines()
    )
    require(
        set(changed) == set(join["scientific_changes"]),
        "incomplete joined code inventory",
    )
    checked_source(
        root,
        REVIEWED_JOIN,
        {**base_files, **actual_changes, **join["scientific_changes"]},
    )
    require(
        not git(
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            *guarded,
        ),
        "joined scientific source has local changes",
    )
    return head


def verify_proposal(proposal, design, exclusions):
    require(
        proposal["status"] == "proposal-only"
        and proposal["contract"] == BASE
        and proposal["issuance"]
        is proposal["owner_release"]
        is proposal["placement"]
        is None,
        "runnable pilot proposal",
    )
    fields(proposal["hosts"], ("A", "B"))
    require(
        proposal["per_host"] == design["readiness_proposal_per_host"]
        and proposal["batch_size"] == 128
        and proposal["per_online_cell_max"] == 2048
        and proposal["assessment_per_opponent_version"] == 16,
        "altered pilot budget",
    )
    require(
        proposal["combined_max"]
        == dict(
            train_steps=16384,
            train_reset_attempts=16392,
            assessment_encounters=192,
            assessment_steps=30720,
            simulator_steps=47104,
        ),
        "two-host census",
    )
    for spec, algs in (
        ("supervised_batches_by_cell", ("ppo", "sac")),
        ("offline_batches_by_cell", ("bc", "iql")),
    ):
        require(
            proposal[spec] == {a + "." + v: 8 for a in algs for v in ("v1", "v2")},
            "minibatch subdivision",
        )
    occupied = [(r.start, r.stop) for r in PROTECTED] + [
        (i, i + 1) for i in RESERVED_SEEDS
    ]
    occupied.extend(exclusions)
    for host in proposal["hosts"].values():
        require(host["scope"] == "f1-pilot", "namespace role")
        expected = {"train-ppo": 2050, "train-sac": 2050, "iid": 32, "held-out": 16}
        fields(host["physical"], expected)
        fields(
            host["rng"],
            [
                b + "/" + r
                for b in ("ppo", "sac", "assessment", "offline")
                for r in design["rng_roles"]
            ],
        )
        for name, (a, b) in (host["physical"] | host["rng"]).items():
            require(b - a == expected.get(name, 1), "pilot range size")
        spans = checked_spans(host["physical"] | host["rng"])
        for a, b in spans:
            require(
                all(b <= lo or a >= hi for lo, hi in occupied),
                "historical or cross-host overlap",
            )
        occupied.extend(spans)


def verify_resources(plan: Artifact, runtime: Artifact, *, checkout: str) -> Artifact:
    root = Path(checkout).resolve(strict=True)
    spec = read(plan, root)
    host = read(runtime, root)
    require(
        spec["schema"] == "football-f1-resource-review/v1"
        and spec["contract"] == BASE
        and spec["runtime_sha256"] == runtime.sha256
        and spec["host_id"] == host["host_id"]
        and host["schema"] == "football-f1-host/v1",
        "resource binding",
    )
    checked_head = checked_contract(root, spec)
    require(
        {
            DESIGN,
            "pyproject.toml",
            "src/football_rl/research/final_contract.py",
            "src/football_rl/research/final_assessment.py",
        }
        <= spec["contract_files"].keys(),
        "missing contract input",
    )
    design = json.loads(safe_path(root, DESIGN).read_bytes())
    require(inventory(design) == design["inventory"], "F1A resource inventory")
    proposal = read(Artifact(**spec["pilot"]), root)
    excluded = read(Artifact(**spec["exclusions"]), root)
    for lo, hi in excluded["ranges"]:
        integer(lo)
        integer(hi, lo + 1)
    verify_proposal(proposal, design, excluded["ranges"])
    for ref in spec["review_inputs"].values():
        Artifact(**ref).verified_path(root)
    project = tomllib.loads((root / "pyproject.toml").read_text())
    limits = proposal["per_host"]
    reasons = []
    deps = project["project"]["dependencies"] + project["build-system"]["requires"]
    for dep in deps:
        name, version = dep.split("==")
        installed = host["packages"].get(name)
        if not installed or installed["version"].split("+")[0] != version:
            reasons.append("dependency " + name)
    if (
        host["python"].split(".")[:2] != ["3", "11"]
        or host["imports"].get("gym_sb3_numpy") is not True
    ):
        reasons.append("runtime import or Python version")
    for field, min_key in (
        ("available_ram_bytes", "min_available_ram_bytes"),
        ("disk_free_bytes", "min_free_disk_bytes"),
    ):
        if type(host[field]) is not int or host[field] < limits[min_key]:
            reasons.append(field)
    if host["ac_power"] is not True:
        reasons.append("AC unconfirmed")
    if host["other_python"] or host["imports"].get("psutil"):
        reasons.append("worker inventory needs review")
    if host["os"].startswith("macOS") and host["historical_services"] is None:
        reasons.append("launch services inventory unavailable")
    if any(v != "-" for v in (host["historical_services"] or {}).values()):
        reasons.append("historical process active")
    if (
        host["backend"].get("torch_threads") != 1
        or host["backend"].get("interop_threads") != 1
    ):
        reasons.append("numerical threads")
    enrollment = {}
    if spec.get("enrollment") is not None:
        from .claims import machine_binding

        enrollment = read(Artifact(**spec["enrollment"]), root)
        require(
            sha(enrollment["registry_id"])
            and enrollment["host_id"] == host["host_id"]
            and machine_binding(enrollment["registry_id"])
            == enrollment["host_binding_sha256"],
            "local custody host identity",
        )
        location = Path(enrollment["host_root"]).resolve(strict=True)
        require(
            str(location) == enrollment["host_root"]
            and location.is_dir()
            and not (location / "worker.lock").exists(),
            "unavailable enrolled root",
        )
    return publish(
        root,
        "resources",
        dict(
            schema="football-f1-resource-readback/v1",
            plan=asdict(plan),
            runtime=asdict(runtime),
            host_id=host["host_id"],
            snapshot_pass=not reasons,
            resource_blockers=reasons,
            join_blockers=spec["join_blockers"],
            transfer_consent=host["private_transfer_consent"],
            **{
                k: enrollment[k]
                for k in ("host_root", "host_binding_sha256")
                if k in enrollment
            },
            **({"reviewed_checkout_head": checked_head} if checked_head else {}),
            allocation_issued=False,
            worker_granted=False,
            inventory=design["inventory"],
        ),
    )


def _fresh_inventory(source_root, host_id):
    """A short-lived probe keeps Torch thread setup out of the host supervisor."""
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "inventory.json"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(source_root / "results/final_readiness/inventory.py"),
                "--host",
                host_id,
                "--output",
                str(target),
            ],
            check=True,
            timeout=120,
        )
        return json.loads(target.read_bytes())


def preflight(root, reg_ref, registry_id, host_root):
    """F2 terminal resource review. This writes a review; it never issues a grant."""
    import psutil
    import shutil
    from .claims import machine_binding

    root = Path(root).resolve(strict=True)
    source = Path(
        os.environ.get("F1_SOURCE_CHECKOUT", Path(__file__).resolve().parents[2])
    ).resolve(strict=True)
    host_root = Path(host_root).resolve(strict=True)
    spec = read(reg_ref, root)
    require(
        spec["schema"] == "football-f1-host-registration/v1"
        and spec["status"] == "registered"
        and spec["scope"] in ("f1-pilot", "f1-production"),
        "unissued F2 registration",
    )
    require(
        host_root.is_dir() and spec["host_id"] in ("A", "B"), "unknown worker entry"
    )
    head = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    ).strip()
    require(head == spec["source_commit"], "F2 source checkout HEAD")
    guarded = ["src", "configs", "pyproject.toml", "results/final_readiness"]
    require(
        not subprocess.check_output(
            [
                "git",
                "-C",
                source,
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                *guarded,
            ]
        ),
        "F2 source checkout changes",
    )
    checked_source(source, head, spec["source_files"])
    checked_inputs = set()
    for cell in spec["cells"].values():
        for ref in cell["inputs"].values():
            a = Artifact(**ref)
            if a not in checked_inputs:
                a.verified_path(root)
                checked_inputs.add(a)
        require(
            cell["inputs"]["driver"]["sha256"] in spec["source_files"].values(),
            "cell driver outside source registration",
        )
    runtime_ref = Artifact(**spec["runtime"])
    require(
        runtime_ref.sha256 == spec["runtime_sha256"], "prepared runtime registration"
    )
    prepared = read(runtime_ref, root)
    live = _fresh_inventory(source, spec["host_id"])
    snapshot = publish(root, "live-runtime", live)
    reasons = []
    stable = (
        "schema",
        "host_id",
        "os",
        "arch",
        "cpu",
        "gpu",
        "python",
        "packages",
        "backend",
        "imports",
        "runtime_hashes",
        "thread_environment",
    )
    if (
        any(prepared.get(k) != live[k] for k in stable)
        or live["host_id"] != spec["host_id"]
    ):
        reasons.append("prepared runtime differs")
    project = tomllib.loads((source / "pyproject.toml").read_text())
    for dep in project["project"]["dependencies"] + project["build-system"]["requires"]:
        name, version = dep.split("==")
        if (live["packages"].get(name) or {}).get("version", "").split("+")[
            0
        ] != version:
            reasons.append("dependency " + name)
    if (
        live["python"].split(".")[:2] != ["3", "11"]
        or live["imports"].get("gym_sb3_numpy") is not True
        or live["backend"].get("torch_threads") != 1
        or live["backend"].get("interop_threads") != 1
    ):
        reasons.append("scientific runtime")
    if (
        live["ac_power"] is not True
        or (live["available_ram_bytes"] or 0) < 3 * 2**30
        or min(
            live["disk_free_bytes"],
            shutil.disk_usage(root).free,
            shutil.disk_usage(host_root).free,
        )
        < 8 * 2**30
    ):
        reasons.append("live power, RAM or free disk")
    caller = {"pid": os.getpid(), "start_unix": psutil.Process().create_time()}
    if (
        any(p != caller for p in live["other_python"])
        or live["imports"].get("psutil")
        or (live["os"].startswith("macOS") and live["historical_services"] is None)
        or any(pid != "-" for pid in (live["historical_services"] or {}).values())
    ):
        reasons.append("unknown or historical worker")
    if (host_root / "worker.lock").exists() or (
        host_root / (spec["allocation"] + ".spent.json")
    ).exists():
        reasons.append("occupied or spent")
    return publish(
        root,
        "preflight",
        dict(
            schema="football-f1-resource-readback/v1",
            registration_sha256=reg_ref.sha256,
            plan=asdict(reg_ref),
            runtime=asdict(runtime_ref),
            live_runtime=asdict(snapshot),
            host_id=spec["host_id"],
            registry_id=sha(registry_id),
            host_root=str(host_root),
            host_binding_sha256=machine_binding(registry_id),
            reviewed_checkout_head=head,
            snapshot_pass=not reasons,
            resource_blockers=reasons,
            join_blockers=[],
            allocation_issued=False,
            worker_granted=False,
        ),
    )


def schedule_check(schedule, version, stage, domains):
    ids = []
    for ordinal, item in enumerate(schedule):
        require(
            item["occurrence"]
            == (
                ordinal
                if stage == "training"
                else (
                    ("greedy", "rush", "angle", "random").index(item["controller"])
                    if stage == "collection"
                    else 0
                )
            )
            and type(item["stratum"]) is int
            and item["stratum"] in (0, 1),
            "reset ordinal or stratum",
        )
        integer(item["physical_id"])
        sha(item["latent_sha256"])
        if stage == "training":
            expected = {
                "v1": ("direct", "dribbling"),
                "v2": ("fixed_actual", "pressure_actual"),
            }[version][item["stratum"]]
            require(item["opponent"] == expected, "training opponent")
        episode = Episode(
            version,
            item["opponent"],
            item["physical_id"],
            item["occurrence"],
            domains["episode_shot"],
            domains["policy_action"],
        )
        ids.append(episode)
    if stage == "training":
        require(
            all(
                {a["stratum"], b["stratum"]} == {0, 1}
                for a, b in zip(schedule[::2], schedule[1::2])
            ),
            "unbalanced paired reset schedule",
        )
    return ids


def verify_pairing(cells, *, complete_block=True):
    """Compare A–D actual role/tensor witnesses and prospective normalized schedules."""
    require(bool(cells), "empty pairing")
    if complete_block:
        fields(cells, "ABCD")
    expected = None
    for condition, cell in cells.items():
        require(condition in "ABCD" and len(condition) == 1, "unknown condition")
        version = "v1" if condition in "AB" else "v2"
        require(cell["version"] == version, "condition mapping")
        dom = cell["domains"]
        require(len({sha(v) for v in dom.values()}) == len(dom), "rng roles alias")
        algorithm = cell["algorithm"]
        online = algorithm in ("ppo", "sac")
        require(online or algorithm in ("bc", "iql"), "unknown learner")
        stage = "training" if online else "offline"
        roles = {"actor_init"} | ({"critic_init"} if algorithm != "bc" else set())
        require(
            roles <= dom.keys()
            and {
                "physical",
                "reset_order",
                "episode_shot",
                "policy_action",
                "online_sampling",
                "prefit_row",
                "offline_row",
                "split_assignment",
                "analysis",
            }
            <= dom.keys(),
            "missing rng role",
        )
        fields(cell["initial_tensors"], roles)
        schedule = cell["schedule"]
        schedule_check(schedule, version, stage, dom)
        require(bool(schedule) == online, "online/offline schedule")
        witnesses = tuple((r, sha(cell["initial_tensors"][r])) for r in sorted(roles))
        common = (
            algorithm,
            cell["block"],
            cell["host_id"],
            dom,
            witnesses,
            [(s["physical_id"], s["stratum"], s["latent_sha256"]) for s in schedule],
        )
        if expected is None:
            expected = common
        require(
            common == expected,
            "paired initialization, host, latent or reset schedule differs",
        )


def reconstruct(events, spec, counts):
    actual = Counter(dict.fromkeys(counts, 0))
    current = None
    cursor = 0
    phase = spec["stage"]
    schedule = spec["schedule"]
    assigned = schedule_check(schedule, spec["version"], phase, spec["domains"])
    for ordinal, e in enumerate(events):
        require(e["seq"] == ordinal, "journal sequence")
        kind = e["kind"]
        if kind in ("reset", "reset_attempt_failed"):
            require(
                phase in STEPS and current is None and cursor < len(assigned),
                "unexpected reset",
            )
            a = assigned[cursor]
            require(
                e["ordinal"] == cursor
                and e["occurrence"] == a.occurrence
                and e["physical_id"] == a.physical_id
                and e["opponent"] == a.opponent
                and e["shot_key"] == a.key("episode_shot")
                and e["policy_key"] == a.key("policy_action"),
                "reset binding",
            )
            if kind == "reset_attempt_failed":
                require(ordinal == len(events) - 1, "failed attempt must remain last")
                actual["attempted_resets"] += 1
                break
            latent = e["latent"]
            fields(latent, LATENTS)
            require(
                all(
                    type(x) in (int, float) and math.isfinite(x)
                    for x in latent.values()
                )
                and digest(canonical(latent)) == schedule[cursor]["latent_sha256"],
                "physical latent mismatch",
            )
            current = 0
            cursor += 1
            actual["attempted_resets"] += 1
        elif kind == "steps":
            require(current is not None, "steps before reset")
            n = e["count"]
            integer(n, 1)
            current += n
            require(current <= 160, "episode horizon")
            actual[STEPS[phase]] += n
        elif kind == "terminal":
            require(current is not None and current > 0, "invalid terminal")
            actual["completed_episodes"] += 1
            current = None
        elif kind == "update":
            role = e["optimizer"]
            n = e["updates"]
            integer(n, 1)
            require(role in OPTIMIZERS, "unknown optimizer")
            actual[role] += n
            require(e["clock"] == actual[role], "optimizer clock")
        elif kind == "sample":
            role = e["counter"]
            n = e["rows"]
            integer(n, 1)
            require(
                role in ("supervised_rows", "offline_rows", "replay_rows"),
                "unassigned row counter",
            )
            actual[role] += n
        else:
            raise ValueError("unknown debit event")
    actual["open_training_episodes"] = int(phase == "training" and current is not None)
    return dict(actual)


def verify_receipt(receipt: Artifact, registration: Artifact) -> Artifact:
    """Offline readback; F1_SUPERVISOR_SHA256 is an independent post-run R6 pin."""
    root = Path(os.environ.get("F1_CUSTODY_ROOT", ".")).resolve(strict=True)
    r = read(receipt, root)
    reg = read(registration, root)
    require(
        reg["schema"] == "football-f1-host-registration/v1"
        and reg["status"] == "registered",
        "unissued registration",
    )
    require(
        r["registration_sha256"] == registration.sha256
        and r["schema"] == "football-final-receipt/v1",
        "receipt binding",
    )
    fields(
        r,
        (
            "schema",
            "registration_sha256",
            "release_sha256",
            "source_commit",
            "runtime_sha256",
            "host_id",
            "claim_id",
            "cell",
            "status",
            "inputs",
            "outputs",
            "counts",
            "resources",
            "failure",
        ),
    )
    for k in ("source_commit", "runtime_sha256", "host_id"):
        require(r[k] == reg[k], "receipt " + k)
    cell = reg["cells"][r["cell"]]
    sup = read(
        Artifact(
            os.environ["F1_SUPERVISOR_PATH"], sha(os.environ["F1_SUPERVISOR_SHA256"])
        ),
        root,
    )
    for k in ("release_sha256", "claim_id", "host_id", "registration_sha256", "status"):
        require(r[k] == sup[k], "scheduler " + k)
    require(
        sup["receipt_sha256"] == receipt.sha256 and sup["cell"] == r["cell"],
        "unreviewed worker receipt",
    )
    sha(r["runtime_sha256"])
    sha(r["release_sha256"])
    require(
        r["inputs"] == cell["inputs"]
        and {"config", "driver", "rng_manifest"} <= r["inputs"].keys(),
        "changed or absent inputs",
    )
    require(cell["stage"] in (*STEPS, "offline"), "unknown cell stage")
    require(
        len(set(cell["domains"].values())) == len(cell["domains"])
        and all(sha(v) for v in cell["domains"].values()),
        "aliased RNG domains",
    )
    if (
        cell["stage"] == "offline"
        or cell.get("condition") in ("B", "D")
        and cell["stage"] == "training"
    ):
        require("dataset_view" in r["inputs"], "missing frozen view")
    if reg["scope"] == "f1-production":
        from .claims import validate_pools

        def parent(pin):
            ref = Artifact(**(reg.get("pool_owners") or sup["pool_owners"])[pin])
            require(ref.sha256 == pin, "pool owner custody")
            return read(ref, root)

        validate_pools(reg, parent)
    else:
        checked_spans(reg["namespace"])
    for assignment in cell["schedule"]:
        require(
            any(
                a <= assignment["physical_id"] < b
                for a, b in reg["physical_ids"].values()
            ),
            "outside physical allocation",
        )
    require(
        reg["scope"] == "f1-production"
        or all(v in reg["namespace"].values() for v in reg["physical_ids"].values()),
        "unknown physical bank",
    )

    if reg["scope"] != "manufactured":
        require(
            cell.get("format") == "r7-native" and not cell.get("fixture_clock_only"),
            "empirical evidence requires native custody",
        )
        source_root = Path(os.environ["F1_SOURCE_CHECKOUT"]).resolve(strict=True)
        checked_source(source_root, reg["source_commit"], reg["source_files"])
        require(
            r["inputs"]["driver"]["sha256"] in reg["source_files"].values(),
            "unbound native driver",
        )
        require(
            sup["clock_basis"] == "external-supervisor"
            and sup["external_wall_seconds"] >= r["resources"]["wall_seconds"]
            and sup["external_peak_rss_bytes"] >= 0,
            "missing external resource measurement",
        )
    for ref in r["inputs"].values():
        Artifact(**ref).verified_path(root)
    outputs = {
        name: Artifact(**ref).verified_path(root) for name, ref in r["outputs"].items()
    }
    require(len(set(outputs.values())) == len(outputs), "duplicate output path")
    finished = r["status"] == "completed"
    require(r["status"] in ("completed", "failed", "stopped"), "unknown disposition")
    if finished:
        require(r["failure"] is None, "spurious failure")
    else:
        require(
            isinstance(r["failure"], dict)
            and {"stage", "last_confirmed_event", "error"} <= r["failure"].keys(),
            "missing stop evidence",
        )
        require(bool(r["failure"]["error"]), "missing failure reason")
    schema = json.loads((Path(__file__).resolve().parents[2] / DESIGN).read_bytes())[
        "receipt_schema"
    ]
    fields(r["counts"], schema["counts"])
    for value in r["counts"].values():
        integer(value)
    fields(r["resources"], schema["resources"])
    native_format = cell.get("format", "fixture-events")
    initial_witness = None
    assessment_witness = None
    if native_format == "fixture-events":
        require(reg["scope"] == "manufactured", "fixture adapter on empirical evidence")
        actual = reconstruct(
            json.loads(outputs["journal"].read_bytes()), cell, schema["counts"]
        )
    elif native_format == "r7-native":
        from . import native

        u = Artifact(**sup["usage"]).verified_path(root)
        if "usage" in outputs:
            require(
                file_digest(outputs["usage"]) == file_digest(u),
                "worker and independent usage custody disagree",
            )
        require(
            not cell.get("fixture_clock_only") or reg["scope"] == "manufactured",
            "fabricated clock scope",
        )
        actual = native.usage(u, r["cell"], schema["counts"], finished)
        if cell["stage"] != "offline":
            assignments = schedule_check(
                cell["schedule"], cell["version"], cell["stage"], cell["domains"]
            )
            open_episode = native.factory_events(
                Artifact(**sup["factory_events"]).verified_path(root),
                r["cell"],
                assignments,
                cell["schedule"],
                actual,
                finished,
            )
            actual["open_training_episodes"] = int(
                cell["stage"] == "training" and open_episode
            )
        if finished and cell["stage"] == "offline":
            initial_witness = native.offline(
                outputs, r["inputs"], root, cell, actual, reg["scope"]
            )
        elif finished and cell["stage"] == "training":
            initial_witness = native.online(
                outputs,
                r["inputs"],
                root,
                cell,
                actual,
                r["source_commit"],
                reg["scope"],
            )
        elif finished and cell["stage"] == "collection":
            require(
                native.collection(outputs, r["inputs"], root, cell["schedule"])
                == actual["collection_steps"],
                "native collection dose",
            )
        if cell["stage"] in ("assessment", "diagnostic") and (
            "cases" in cell or reg["scope"] != "manufactured"
        ):
            assessment_files = dict(outputs)
            if not finished:
                folder = receipt.verified_path(root).parent
                for key, name in (
                    ("rows", "rows.jsonl"),
                    ("terminals", "terminals.jsonl.gz"),
                ):
                    if key not in outputs and name in sup["native_files"]:
                        path = (folder / name).relative_to(root).as_posix()
                        assessment_files[key] = Artifact(
                            path, sup["native_files"][name]
                        ).verified_path(root)
            assessment_witness = native.assessment(
                assessment_files, r["inputs"], root, cell, actual, finished
            )
        actual = dict(actual)
    else:
        raise ValueError("unsupported native evidence format")
    require(actual == r["counts"], "actual work differs from saved journal")
    if cell["stage"] == "offline":
        require(
            all(
                actual[k] == 0
                for k in (
                    *STEPS.values(),
                    "attempted_resets",
                    "completed_episodes",
                    "open_training_episodes",
                    "branch_restores",
                    "supervised_updates",
                    "supervised_rows",
                    "replay_rows",
                )
            ),
            "environment or online work during offline fitting",
        )
    else:
        require(
            all(
                actual[role] == 0
                for stage, role in STEPS.items()
                if stage != cell["stage"]
            ),
            "wrong stage simulator exposure",
        )
    check_resource_receipt(actual, cell["limits"], completed=finished)
    if finished:
        require(
            set(cell["required_outputs"]) <= outputs.keys(), "missing endpoint evidence"
        )
        for name, n in cell["exact"].items():
            require(actual[name] == n, "registered endpoint dose")
    if finished and cell["stage"] in ("training", "offline"):
        import torch

        algorithm = cell["algorithm"]
        expected = {
            "ppo": {"ppo_joint_updates"},
            "sac": {"actor_updates", "joint_critic_updates", "temperature_updates"},
            "bc": {"actor_updates"},
            "iql": {"actor_updates", "joint_critic_updates", "value_updates"},
        }[algorithm]
        require(
            (algorithm in ("ppo", "sac")) == (cell["stage"] == "training"),
            "learner/stage mismatch",
        )
        if actual["supervised_updates"]:
            expected.add("supervised_updates")
        if native_format == "fixture-events":
            states = torch.load(
                outputs["optimizers"], map_location="cpu", weights_only=True
            )
            fields(states, expected)
            for role, opt in states.items():
                params = [v for group in opt["param_groups"] for v in group["params"]]
                clocks = [v["step"].item() for v in opt["state"].values()]
                require(
                    set(opt["state"]) <= set(params)
                    and all(k == actual[role] for k in clocks)
                    and bool(clocks) == bool(actual[role]),
                    "native Adam clock",
                )
        require(
            all(actual[k] == 0 for k in set(OPTIMIZERS) - expected),
            "unexpected optimizer",
        )
        require(
            actual["supervised_rows"] == 128 * actual["supervised_updates"],
            "supervised row exposure",
        )
        if algorithm == "sac":
            n = max(0, actual["train_steps"] - 512)
            require(
                all(
                    actual[k] == n
                    for k in (
                        "actor_updates",
                        "joint_critic_updates",
                        "temperature_updates",
                    )
                )
                and actual["replay_rows"] == 64 * n,
                "native SAC schedule",
            )
        if cell["stage"] == "offline":
            require(
                actual["offline_rows"] == 128 * actual["actor_updates"]
                and all(actual[k] == actual["actor_updates"] for k in expected),
                "offline shared row/update exposure",
            )
    require(r["resources"] == sup["resources"], "external resource debit")
    for k, v in r["resources"].items():
        require(
            type(v) in (int, float) and math.isfinite(v) and v >= 0,
            "resource debit " + k,
        )
    charged_files = outputs
    if native_format == "r7-native":
        # External usage/factory ledgers may be billed at host level. Independently
        # inventory the native output directory including unlisted partial files.
        folder = receipt.verified_path(root).parent
        charged_files = {
            p.name: p
            for p in folder.iterdir()
            if p.is_file() and p != receipt.verified_path(root)
        }
        for p in charged_files.values():
            require(
                p.resolve().is_relative_to(root) and not p.is_symlink(), "output link"
            )
        require(
            {p.name: file_digest(p) for p in charged_files.values()}
            == sup["native_files"],
            "native output inventory",
        )
        external = set(outputs.values()) - set(charged_files.values())
        # R2 charges the cell-specific R7 event journal outside its actor folder.
        # R5 snapshots its own usage in the output folder instead.
        if external:
            allowed = {
                Artifact(**sup[k]).verified_path(root)
                for k in ("usage", "factory_events")
                if k in sup
            }
            require(external <= allowed, "unverified external charged output")
            charged_files = {p: p for p in set(charged_files.values()) | external}
    require(
        sum(p.stat().st_size for p in charged_files.values())
        == r["resources"]["output_bytes"],
        "actual output bytes",
    )
    overruns = [k for k, v in cell["resource_limits"].items() if r["resources"][k] > v]
    require(not finished or not overruns, "successful cell exceeds release")
    return publish(
        root,
        "receipt",
        dict(
            schema="football-f1-independent-receipt/v1",
            receipt=asdict(receipt),
            registration=asdict(registration),
            supervisor_sha256=os.environ["F1_SUPERVISOR_SHA256"],
            status=r["status"],
            native_initial=initial_witness,
            **(
                {"assessment_witness": assessment_witness}
                if assessment_witness is not None
                else {}
            ),
            initial_tensors=(
                native.role_hashes(cell["algorithm"], initial_witness)
                if initial_witness is not None
                else None
            ),
            actual=actual,
            resources=r["resources"],
            external_wall_seconds=sup.get("external_wall_seconds"),
            overruns=overruns,
            failure=r["failure"],
            relaunch=False,
        ),
    )
