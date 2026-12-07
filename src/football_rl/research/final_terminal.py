"""Operator commands for the F2 native bridge. A prepared job has no grant."""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

from .final_contract import Artifact
from .final_data import reference
from .final_jobs import (
    Jobs,
    DESIGN,
    PILOT,
    REPO,
    ONLINE,
    original_checkpoints,
    production_pools,
    put,
    store,
    git,
    stage_file,
)
from .protocol import canonical, digest, file_digest, identifier, safe_path
from .reservations import PROTECTED, RESERVED_SEEDS
from results.final_readiness.claims import Registry, machine_binding, require
from results.final_readiness.resources import read, verify_pairing


def source_check(reg):
    require(
        git("rev-parse", "HEAD").decode().strip() == reg["source_commit"],
        "checkout differs from registration",
    )
    require(
        not git(
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
            "configs",
            "results/final_readiness",
            "pyproject.toml",
        ),
        "native source has local modifications",
    )
    for path, sha in reg["source_files"].items():
        Artifact(path, sha).verified_path(REPO)


def registry(control):
    return Registry(
        control / "registry.sqlite", (control / "identity").read_text().strip()
    )


def closure(root, db, job, *, complete=True):
    ref = reference(root, safe_path(root, "work/" + job + "/closure.json"))
    data = read(ref, root)
    with db.transaction() as con:
        match = con.execute(
            "select d.supervisor_sha from dead d join claims c on c.claim_id=d.claim_id where c.allocation=? and c.claim_id=?",
            (job, data["claim_id"]),
        ).fetchone()
    require(
        match == (ref.sha256,) and (not complete or data["status"] == "completed"),
        "missing confirmed closure: " + job,
    )
    return data


def frozen_views(root, db):
    from .final_readback import read_frozen_views

    coll = closure(root, db, "collect")
    frozen = read(reference(root, root / "views/frozen.json"), root)
    require(
        frozen["claim"] == coll["claim_id"], "coverage freeze belongs to another claim"
    )
    views = frozen["views"]
    for v, pair in views.items():
        record = read(Artifact(**coll["cells"]["demo-" + v]["receipt"]), root)
        for ref in pair.values():
            require(
                read(Artifact(**ref), root)["collection"]
                == record["outputs"]["collection"],
                "unverified demonstration source",
            )
    read_frozen_views(views, root)
    return {
        arm: Artifact(**views[v][recipe])
        for arm, (v, recipe) in DESIGN["conditions"].items()
    }


def freeze(root, db):
    from .final_data import freeze_views

    coll = closure(root, db, "collect")
    result = {}
    for v in ("v1", "v2"):
        native = read(Artifact(**coll["cells"]["demo-" + v]["receipt"]), root)
        union = Artifact(**native["outputs"]["collection"])
        assign = Artifact(**native["inputs"]["assignment"])
        result[v] = {}
        directory = root / "views" / v
        if not directory.exists():
            freeze_views(union, assign, output_root=str(root))
        for recipe in ("original", "improved"):
            ref = reference(root, directory / recipe / "view.json")
            require(
                read(ref, root)["collection"] == asdict(union),
                "different coverage source",
            )
            result[v][recipe] = asdict(ref)
    from .final_readback import read_frozen_views

    read_frozen_views(result, root)
    return put(root, "views/frozen.json", dict(claim=coll["claim_id"], views=result))


def fit_actors(root, db, stage, m3):
    actors = {}
    for algo, n in DESIGN["blocks"].items():
        online = algo in ONLINE
        if stage != "endpoint" and not online:
            continue
        for block in range(n):
            c = closure(root, db, f"fit-{algo}-{block}")
            reg = read(Artifact(**c["registration"]), root)
            paired = {}
            for arm in "ABCD":
                name = f"{algo}.{block}.{arm}"
                info = c["cells"][name]
                native = read(Artifact(**info["receipt"]), root)
                qa = read(Artifact(**info["qa"]), root)
                require(
                    qa["status"] == "completed" and qa["receipt"] == info["receipt"],
                    "missing independent learner readback",
                )
                paired[arm] = dict(
                    reg["cells"][name], initial_tensors=qa["initial_tensors"]
                )
                dose = (
                    DESIGN["online_transitions_per_fit"]
                    if online
                    else DESIGN["offline_batches"]
                )
                for d in (
                    DESIGN["online_diagnostics"] if stage == "diagnostic" else [dose]
                ):
                    role = f"actor-{d}.zip" if online else "checkpoint"
                    ref = Artifact(**native["outputs"][role])
                    ref.verified_path(root)
                    actors[f"{name}@{d}"] = ref
            verify_pairing(paired)
    if stage == "endpoint":
        for (algo, seed), sha in original_checkpoints(REPO).items():
            if algo in ONLINE:
                p = (
                    m3
                    / f"artifacts/m3-official-v1/official-01/{algo}-s{seed}/m3-official-v1-{algo}-official-s{seed}.zip"
                )
            else:
                p = REPO / f"results/m4_fits/{algo}-s{seed}/checkpoint.pt"
            actors[f"historical.{algo}.{seed}@0"] = stage_file(root, p, sha)
    return actors


def prepare(args, root):
    from results.final_readiness.inventory import probe

    job = args.job
    identifier(job)
    pilot = job == "pilot-" + args.host.lower()
    require(
        pilot
        or job in ("collect", "endpoint", "diagnostic", "hybrid")
        or re.fullmatch(r"fit-(ppo|sac|bc|iql)-[0-3]", job),
        "unknown job",
    )
    sec = args.seconds if args.seconds is not None else (900 if pilot else None)
    cap = args.output_mib if args.output_mib is not None else (1024 if pilot else None)
    require(
        sec and sec > 0 and cap and cap > 0,
        "production requires explicit worker seconds and output MiB",
    )
    require(not pilot or (sec == 900 and cap == 1024), "registered pilot envelope")
    existing = safe_path(root, f"plans/{job}/candidate.json")
    if existing.exists():
        ref = reference(root, existing)
        saved = read(ref, root)
        require(
            saved["custody_root"] == str(root)
            and saved["host_id"] == args.host
            and saved["output_bytes_max"] == cap * 2**20
            and saved["worker_seconds"] == sec
            and (
                args.base == saved["physical_ids"]["demo"][0]
                if job == "collect"
                else args.base is None
            ),
            "existing prepared plan uses a different host, namespace or envelope",
        )
        source_check(saved)
        return ref
    parent = {}
    if job != "collect":
        require(args.base is None, "only collection owns the production namespace")
    if pilot:
        require(args.base is None, "pilot uses accepted namespace proposal")
        physical = PILOT["hosts"][args.host]["physical"]
        rng = PILOT["hosts"][args.host]["rng"]
    elif job == "collect":
        require(args.base is not None, "supply R7-cleared production base")
        physical, rng = production_pools(args.base)
        for p in PILOT["hosts"].values():
            for span in list(p["physical"].values()) + list(p["rng"].values()):
                require(
                    all(
                        max(lo, span[0]) >= min(hi, span[1])
                        for lo, hi in [*physical.values(), *rng.values()]
                    ),
                    "overlap with readiness pilot",
                )
    else:
        db = registry(args.control)
        parent["collect"] = Artifact(**closure(root, db, "collect")["registration"])
        master = read(parent["collect"], root)
        require(
            master["scope"] == "f1-production" and master["allocation"] == "collect",
            "wrong namespace owner",
        )
        physical = master["physical_ids"]
        rng = {k: v for k, v in master["namespace"].items() if k not in physical}
    if pilot or job == "collect":
        with registry(args.control).transaction() as con:
            for lo, hi in (*physical.values(), *rng.values()):
                require(
                    con.execute(
                        "select 1 from spans where lo<? and hi>? limit 1", (hi, lo)
                    ).fetchone()
                    is None,
                    "candidate overlaps an existing reservation",
                )
    runtime = store(root, "runtime", probe(args.host, REPO))
    j = Jobs(
        root, job, args.host, runtime, sec, cap * 2**20, physical, rng, pilot=pilot
    )
    if pilot:
        from .final_prepare import prepare_pilot_view

        view = prepare_pilot_view(
            REPO / "results/m4_dataset/transitions.npz", output_root=str(root)
        )
        for algo in ("ppo", "sac", "bc", "iql"):
            j.fits(algo, 0, dict(B=view, D=view))
        j.evaluation("timing", {"heuristic.greedy@0": j.controller_refs["greedy"]})
    elif job == "collect":
        j.collection()
    elif job.startswith("fit-"):
        _, algo, b = job.split("-")
        block = int(b)
        require(block < DESIGN["blocks"][algo], "invalid block")
        j.fits(algo, block, frozen_views(root, db))
    else:
        if job == "hybrid":
            closure(root, db, "endpoint")
        actors = fit_actors(root, db, job, args.m3_root)
        if job == "endpoint":
            actors.update({f"heuristic.{k}@0": a for k, a in j.controller_refs.items()})
        j.evaluation(job, actors)
    result = j.record(parent)
    source_check(result)
    return put(root, f"plans/{job}/candidate.json", result)


def issues(args, root, db):
    path = f"plans/{args.job}/candidate.json"
    candidate = read(Artifact(path, args.plan_sha), root)
    require(
        candidate["status"] == "prepared"
        and candidate["allocation"] == args.job
        and candidate["custody_root"] == str(root),
        "candidate custody",
    )
    source_check(candidate)
    issued = put(
        root,
        f"plans/{args.job}/registered.json",
        dict(candidate, status="registered", owner_reference=args.owner_reference),
    )
    with db.transaction() as con:
        prior = con.execute(
            "select record from issues where allocation=?", (args.job,)
        ).fetchone()
    if prior:
        require(prior == (issued.sha256,), "different prior issue")
    else:
        db.mirror(issued, root, r7_sha256=issued.sha256)
    return issued


def owner_release(args, root, db, reg, ref, host_root):
    from results.final_readiness.resources import preflight

    reviewed = preflight(root, ref, db.identity, host_root)
    qa = read(reviewed, root)
    require(
        qa["snapshot_pass"] and not qa["join_blockers"],
        "R6 preflight failed: " + str(qa),
    )
    end = datetime.fromisoformat(args.until)
    require(
        end.tzinfo is not None
        and end.timestamp() >= time.time() + reg["worker_seconds"],
        "insufficient confirmed window",
    )
    release = dict(
        schema="football-f1-owner-release/v1",
        allocation=args.job,
        registration_sha256=ref.sha256,
        plan_sha256=ref.sha256,
        resource_review_sha256=reviewed.sha256,
        runtime_sha256=reg["runtime_sha256"],
        registry_id=db.identity,
        host_binding_sha256=machine_binding(db.identity),
        host_root=str(host_root),
        host_id=reg["host_id"],
        start_unix=time.time(),
        end_unix=end.timestamp(),
        worker_seconds=reg["worker_seconds"],
        attempts=1,
        owner_reference=args.owner_reference,
    )
    release["review"] = asdict(reviewed)
    return put(
        root, f"plans/{args.job}/releases/{digest(canonical(release))}.json", release
    )


def launch(args, root, db, reg, ref, host_root):
    from results.final_readiness.resources import preflight
    from .final_watch import supervise

    release = read(
        Artifact(
            f"plans/{args.job}/releases/{args.release_sha}.json", args.release_sha
        ),
        root,
    )
    require(
        release["registration_sha256"] == ref.sha256
        and reg["custody_root"] == str(root),
        "release binding",
    )
    require(
        not safe_path(root, "work/" + args.job).exists(),
        "existing output; preserve original attempt",
    )
    source_check(reg)
    review = Artifact(**release["review"])
    current = preflight(root, ref, db.identity, host_root)
    grant = db.grant(
        release,
        owner_sha256=args.release_sha,
        review=review,
        live_review=current,
        root=root,
    )
    return supervise(root, db, reg, ref, grant, live_review=current)


def status(root, db, job):
    with db.transaction() as con:
        row = con.execute(
            """select i.record,c.claim_id,l.host,d.supervisor_sha,d.elapsed
            from issues i left join claims c using (allocation)
            left join live l on c.claim_id=l.claim_id left join dead d on c.claim_id=d.claim_id
            where i.allocation=?""",
            (job,),
        ).fetchone()
    if row is None:
        return {
            "state": (
                "prepared"
                if (root / "plans" / job / "candidate.json").is_file()
                else "unissued"
            )
        }
    pin, claim, live, closed, seconds = row
    result = dict(
        registration_sha256=pin,
        claim_id=claim,
        closed_sha256=closed,
        worker_seconds=seconds,
    )
    result["state"] = "registered" if not claim else "active" if live else "closed"
    if closed:
        result["state"] = read(Artifact(f"work/{job}/closure.json", closed), root)[
            "status"
        ]
    if live:
        entries = sorted(
            (root / "work" / job).glob("*.entry.json"),
            key=lambda p: p.stat().st_mtime_ns,
        )
        result["last_entered"] = (
            entries[-1].name.removesuffix(".entry.json") if entries else None
        )
        result["cells_entered"] = len(entries)
    return result


def stage_readback(root, db, job):
    from .final_watch import replay
    from .final_assessment import (
        assignment,
        cell_readback,
        contrast,
        CONTRASTS,
        hybrid_effect,
    )
    from .final_controllers import verify_prefix_pair
    from .final_contract import Assessment, assessment_slots
    from results.final_readiness.native import jsonlines
    import numpy as np

    saved = closure(root, db, job, complete=False)
    grant_ref = Artifact(**saved["grant"])
    claim = read(grant_ref, root)
    with db.transaction() as con:
        require(
            con.execute(
                "select grant_sha from claims where claim_id=?", (saved["claim_id"],)
            ).fetchone()
            == (grant_ref.sha256,)
            and claim["release_sha256"] == saved["release_sha256"],
            "unverified grant",
        )
    release = read(
        Artifact(
            f"plans/{job}/releases/{claim['release_sha256']}.json",
            claim["release_sha256"],
        ),
        root,
    )
    original = Artifact(**release["review"])
    require(
        original.sha256 == release["resource_review_sha256"], "owner review differs"
    )
    for review_ref in (original, Artifact(**saved["dispatch_review"])):
        review = read(review_ref, root)
        require(
            review["registration_sha256"] == claim["registration_sha256"]
            and review["runtime"]["sha256"] == claim["runtime_sha256"]
            and review["snapshot_pass"]
            and not review["join_blockers"],
            "unverified resource review",
        )
        Artifact(**review["live_runtime"]).verified_path(root)
    Artifact(**saved["worker_log"]).verified_path(root)
    regref = Artifact(**saved["registration"])
    reg = read(regref, root)
    result = dict(
        status=saved["status"],
        claim_id=saved["claim_id"],
        errors=saved["errors"],
        host_actual=saved["host_actual"],
        verified_cells={},
    )
    for name, state in saved["attempts"].items():
        for key in ("journal", "factory_events", "native_receipt", "entry"):
            if key in state:
                Artifact(**state[key]).verified_path(root)
        folder = safe_path(root, reg["cells"][name]["receipt_path"]).parent
        for file, sha in state.get("native_files", {}).items():
            require(
                file_digest(folder / file) == sha, "partial output differs: " + name
            )
    panel = {}
    for name, entry in saved["cells"].items():
        receipt = Artifact(**entry["receipt"])
        matched = replay(root, regref, receipt, Artifact(**entry["supervisor"]))
        require(asdict(matched) == entry["qa"], "independent readback differs: " + name)
        qa = read(matched, root)
        result["verified_cells"][name] = dict(
            qa=asdict(matched),
            actual=qa["actual"],
            resources=qa["resources"],
            status=qa["status"],
        )
        if saved["status"] == "completed" and job in (
            "endpoint",
            "diagnostic",
            "hybrid",
        ):
            native = read(receipt, root)
            for row in jsonlines(
                Artifact(**native["outputs"]["rows"]).verified_path(root)
            ):
                case = Assessment(**row["case"])
                require(
                    case not in panel and case.stage == job,
                    "unexpected assessment case",
                )
                panel[case] = row
    if saved["status"] == "completed":
        require(
            set(result["verified_cells"]) == set(reg["cells"]), "incomplete readback"
        )
        if job in ("endpoint", "diagnostic", "hybrid"):
            require(
                panel.keys() == {c for c in assessment_slots(DESIGN) if c.stage == job},
                "incomplete assessment census",
            )
            result["cells"] = [
                dict(key=k, **v) for k, v in cell_readback(panel).items()
            ]
        if job in ("endpoint", "hybrid"):
            owner = read(
                Artifact(**reg["pool_owners"][next(iter(reg["pool_owners"]))]), root
            )

            def generator(bank):
                return np.random.default_rng(owner["namespace"][bank + "/analysis"][0])

            if job == "endpoint":
                result["active_defense"] = {
                    a: {
                        bank: {
                            key: contrast(
                                DESIGN,
                                panel,
                                a,
                                key,
                                bank,
                                analysis_rng=generator(bank),
                            )
                            for key in CONTRASTS
                        }
                        for bank in ("iid", "held_out")
                    }
                    for a in DESIGN["blocks"]
                }
            else:
                ll = closure(root, db, "endpoint")
                for name, entry in saved["cells"].items():
                    native = read(Artifact(**entry["receipt"]), root)
                    other = read(
                        Artifact(
                            **ll["cells"]["endpoint." + name.split(".", 1)[1]][
                                "receipt"
                            ]
                        ),
                        root,
                    )
                    require(
                        other["inputs"]["actor"] == native["inputs"]["actor"],
                        "different LL actor",
                    )
                    binding = read(Artifact(**native["inputs"]["binding"]), root)

                    def rows(record, role):
                        return jsonlines(
                            Artifact(**record["outputs"][role]).verified_path(root)
                        )

                    left, right, reference_rows = (
                        rows(other, "terminals"),
                        rows(native, "terminals"),
                        rows(other, "rows"),
                    )
                    for witness in right:
                        case = Assessment(**witness["case"])
                        peer = next(left)
                        base = Assessment(**peer["case"])
                        row = next(reference_rows)
                        require(
                            asdict(base)
                            == dict(asdict(case), stage="endpoint")
                            == row["case"],
                            "LL reuse assignment",
                        )
                        require(
                            panel[case]["observed_flight"] == row["observed_flight"]
                            and (
                                row["observed_flight"]
                                or all(
                                    panel[case][k] == row[k]
                                    for k in ("steps", "outcome", "sparse_return")
                                )
                            ),
                            "LL reuse terminal",
                        )
                        verify_prefix_pair(
                            canonical(peer["info"]["final_terminal"]["raw_prefix"]),
                            canonical(witness["info"]["final_terminal"]["raw_prefix"]),
                            episode=assignment(case, binding),
                            ll_sha256=row["possession_prefix"],
                            la_sha256=panel[case]["possession_prefix"],
                        )
                        panel[base] = row
                result["LA_minus_LL"] = {
                    f"{a}.{arm}.{v}": hybrid_effect(
                        DESIGN, panel, a, arm, v, analysis_rng=generator("iid")
                    )
                    for a in ONLINE
                    for arm in "ABCD"
                    for v in ("v1", "v2")
                }
    result["attempts"] = saved["attempts"]
    return put(root, f"work/{job}/readback.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="absolute custody directory, separate per pilot/production",
    )
    parser.add_argument(
        "--control",
        required=True,
        type=Path,
        help="absolute path of the single central registry directory",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="provision the shared control directory once")
    sub.add_parser(
        "freeze",
        help="verify the completed collection and freeze the four native views",
    )
    for action in ("prepare", "issue", "release", "launch", "status", "readback"):
        p = sub.add_parser(action)
        p.add_argument("job")
        if action == "prepare":
            p.add_argument("--host", choices=("A", "B"), required=True)
            p.add_argument("--seconds", type=int)
            p.add_argument("--output-mib", type=int)
            p.add_argument("--base", type=int)
            p.add_argument(
                "--m3-root", type=Path, default=REPO.parent / "football-1v1-rl"
            )
        if action == "issue":
            p.add_argument("--plan-sha", required=True)
        if action in ("issue", "release"):
            p.add_argument("--owner-reference", required=True)
        if action in ("release", "launch"):
            p.add_argument("--registration-sha", required=True)
        if action == "release":
            p.add_argument(
                "--until", required=True, help="confirmed end with explicit UTC offset"
            )
        if action == "launch":
            p.add_argument("--release-sha", required=True)
    args = parser.parse_args(argv)
    require(
        args.control.is_absolute() and args.root.is_absolute(),
        "use absolute custody and control paths",
    )
    root = args.root.resolve()
    args.control = args.control.resolve()
    require(
        not root.is_relative_to(args.control) and not args.control.is_relative_to(root),
        "separate custody and registry directories",
    )
    if args.command == "init":
        args.control.mkdir(parents=True, exist_ok=False)
        identity = digest(uuid.uuid4().bytes)
        exclusions = json.loads(
            (REPO / "results/final_readiness/exclusions.json").read_bytes()
        )["ranges"]
        Registry.initialize(
            args.control / "registry.sqlite",
            identity,
            [
                *exclusions,
                *((r.start, r.stop) for r in PROTECTED),
                *((n, n + 1) for n in RESERVED_SEEDS),
            ],
        )
        (args.control / "identity").write_text(identity + "\n")
        for host in ("A", "B"):
            (args.control / "hosts" / host).mkdir(parents=True)
        print(identity)
        return
    if hasattr(args, "job"):
        identifier(args.job)
    db = registry(args.control)
    os.environ["F1_SOURCE_CHECKOUT"] = str(REPO)
    if args.command == "prepare":
        root.mkdir(parents=True, exist_ok=True)
        scope = args.job if args.job.startswith("pilot-") else "production"
        put(root, "custody.json", dict(scope=scope, registry=db.identity))
        result = prepare(args, root)
    elif args.command == "status":
        result = status(root, db, args.job)
    elif args.command == "freeze":
        result = freeze(root, db)
    elif args.command == "readback":
        result = stage_readback(root, db, args.job)
    elif args.command == "issue":
        require(
            args.owner_reference.strip(),
            "explicit owner authorization reference required",
        )
        result = issues(args, root, db)
    else:
        ref = Artifact(f"plans/{args.job}/registered.json", args.registration_sha)
        reg = read(ref, root)
        require(
            status(root, db, args.job)["registration_sha256"] == ref.sha256
            and reg["custody_root"] == str(root),
            "unmirrored issue",
        )
        host_root = args.control / "hosts" / reg["host_id"]
        require(os.name == "posix", "POSIX process-group supervisor required")
        if args.command == "release":
            require(
                args.owner_reference.strip(),
                "explicit owner release reference required",
            )
            result = owner_release(args, root, db, reg, ref, host_root)
        else:
            result = launch(args, root, db, reg, ref, host_root)
    print(
        json.dumps(
            asdict(result) if isinstance(result, Artifact) else result, sort_keys=True
        )
    )
    if (
        args.command in ("readback", "launch")
        and read(result, root)["status"] != "completed"
    ):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
