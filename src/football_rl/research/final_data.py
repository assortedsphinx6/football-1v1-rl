"""F1B collection and view adapters. All Artifact paths use the explicit output_root.

A collection plan pins assignment, runtime, config and driver Artifacts plus cell.
Trusted run.final_context supplies registration/release/runtime SHA-256, host_id and claim_id.
The manifest pins the version's factory, fixed controller sources, RNG manifest and
one shared ordered list of {stratum, split, ordinal, physical_id, scenario} starts.
All JSON inputs use Artifact objects serialized as {path, sha256}. A collection
carries one packed little-endian row file and an index of sealed raw episodes.
A view.json selects episode indices in slot/controller order, with chronological
steps within each episode. prefit_rows accepts only the improved training view.

Assignment schema football-final-demo-assignment/v1 has version, source_commit,
factory (Artifact), controllers (name to Artifact), rng (Artifact with episode_shot
and policy_action domain digests), starts (Artifact with the 750 ordered slots).
Factory and controller manifests bind the implementations selected by the issuer.
The raw dtype ROW records phase before action and release on that transition.
Union episode indices identify rows across views. Ordered identity digests cover
(episode, step) and the expanded digest covers every column, including labels.
The original and improved view.json files reference the same immutable rows.bin.
The collector returns collection.json. The freezer returns (original, improved).
The receipt's usage output is the exact cell's byte slice of the counted journal.
"""

from contextlib import contextmanager
from dataclasses import asdict, fields as dataclass_fields
import json
import shutil
from pathlib import Path
import sys
import time

import numpy as np

from ..env import Scenario, bounded_action
from ..offline_data import ROOT, array_hash, require
from .benchmark import ACTIVE, OUTCOMES, sha
from .final_contract import (
    Artifact,
    Factory,
    CollectionIdentity,
    Episode,
    dataset_slots,
    validate_coverage,
)
from .lifecycle import Execution, write_new
from .protocol import canonical, digest, fields, file_digest, integer, safe_path

DESIGN = json.loads((ROOT / "configs/final_integration_v1.json").read_bytes())
OPPONENTS = {"v1": ("direct", "dribbling"), "v2": ("fixed_actual", "pressure_actual")}
CONTROLLERS = ("greedy", "rush", "angle", "random")
CLASSES = ("ongoing", *OUTCOMES)
ROW = np.dtype(
    [
        ("episode", "<i4"),
        ("step", "<i4"),
        ("obs", "<f4", (14,)),
        ("action", "<f4", (2,)),
        ("projected", "<f8", (2,)),
        ("reward", "<f4"),
        ("next_obs", "<f4", (14,)),
        ("terminated", "?"),
        ("truncated", "?"),
        ("phase", "u1"),
        ("release", "?"),
        ("terminal_class", "u1"),
    ]
)


def custody_root(path):
    path = Path(path)
    require(
        path.is_absolute() and path.is_dir(), "Absolute existing custody root required"
    )
    return path.resolve(strict=True)


def _peak_rss():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def read_bytes(root, ref):
    path = safe_path(root, ref.path)
    data = path.read_bytes()
    require(digest(data) == ref.sha256, f"Custody digest mismatch for {ref.path}")
    return data


def read_json(root, ref):
    return json.loads(read_bytes(root, ref))


def reference(root, path):
    return Artifact(path.relative_to(root).as_posix(), file_digest(path))


def save(root, path, value):
    write_new(path, value)
    return reference(root, path)


def _registered_plan(root, ref, run):
    require(
        run._spec["inputs"].get(ref.path) == ref.sha256, "Unregistered adapter plan"
    )
    plan = read_json(root, ref)
    require(plan["cell"] in run.per_cell, "Unregistered execution cell")
    return plan


@contextmanager
def stage(root, folder, plan, run, inputs):
    """Record actual completed debits and preserve the independent begin journal on failure."""
    started, cpu = time.monotonic(), time.process_time()
    cell = plan["cell"]
    before = run.per_cell[cell].copy()
    journal_offset = run.journal.stat().st_size
    ctx = run.final_context
    runtime = Artifact(**plan["runtime"])
    runtime.verified_path(root)
    for key in ("registration_sha256", "release_sha256", "runtime_sha256"):
        sha(ctx[key])
    require(
        ctx["runtime_sha256"] == runtime.sha256
        and bool(ctx["claim_id"])
        and bool(ctx["host_id"]),
        "Invalid trusted grant context",
    )
    for name in ("config", "driver"):
        inputs[name] = Artifact(**plan[name])
    for ref in inputs.values():
        ref.verified_path(root)
    header = dict(
        schema=DESIGN["receipt_schema"]["id"],
        registration_sha256=ctx["registration_sha256"],
        release_sha256=ctx["release_sha256"],
        source_commit=run._spec["source_commit"],
        runtime_sha256=runtime.sha256,
        cell=cell,
        host_id=ctx["host_id"],
        claim_id=ctx["claim_id"],
        inputs={name: asdict(ref) for name, ref in inputs.items()},
    )
    folder.mkdir(parents=True, exist_ok=False)
    outputs = {}
    counts = dict.fromkeys(DESIGN["receipt_schema"]["counts"], 0)
    failure = None
    try:
        yield outputs
    except BaseException as exc:
        failure = dict(
            stage=cell, error=str(exc), last_confirmed_event=run.per_cell[cell].copy()
        )
        raise
    finally:
        for key, old in before.items():
            if key in counts:
                counts[key] = run.per_cell[cell][key] - old
        if run.pending and run.pending["cell"] == cell:
            counts["attempted_resets"] += run.pending["counts"].get(
                "attempted_resets", 0
            )
        with (
            run.journal.open("rb") as source,
            (folder / "usage.jsonl").open("xb") as dest,
        ):
            source.seek(journal_offset)
            shutil.copyfileobj(source, dest)
        outputs["usage"] = asdict(reference(root, folder / "usage.jsonl"))
        # Preserve any raw partial scientific files and include them in host byte accounting.
        known = {v["path"] for v in outputs.values()}
        for path in folder.iterdir():
            if path.is_file() and path.relative_to(root).as_posix() not in known:
                outputs["partial_" + path.name] = asdict(reference(root, path))
        rss = _peak_rss()
        costs = dict(
            wall_seconds=time.monotonic() - started,
            cpu_seconds=time.process_time() - cpu,
            peak_rss_bytes=rss,
            output_bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
        )
        save(
            root,
            folder / "receipt.json",
            dict(
                header,
                outputs=outputs,
                counts=counts,
                resources=costs,
                failure=failure,
                status="failed" if failure else "completed",
            ),
        )


def _assignments(root, ref):
    manifest = read_json(root, ref)
    require(
        manifest["schema"] == "football-final-demo-assignment/v1", "Assignment schema"
    )
    version = manifest["version"]
    factory = Artifact(**manifest["factory"])
    factory.verified_path(root)
    fields(manifest["controllers"], CONTROLLERS)
    for value in manifest["controllers"].values():
        Artifact(**value).verified_path(root)
    rng = read_json(root, Artifact(**manifest["rng"]))
    starts = read_json(root, Artifact(**manifest["starts"]))
    slots = list(dataset_slots(DESIGN))
    require(len(starts) == len(slots) == 750, "Start allocation size")
    seen = set()
    rows = []
    for slot, start in zip(slots, starts, strict=True):
        require(
            (start["stratum"], start["split"], start["ordinal"])
            == (slot.stratum, slot.split, slot.ordinal),
            "Slot or split mismatch",
        )
        sid = start["physical_id"]
        integer(sid)
        require(sid not in seen, "Duplicate physical start or split leakage")
        seen.add(sid)
        scenario = start["scenario"]
        fields(scenario, [f.name for f in dataclass_fields(Scenario)])
        require(
            all(type(v) in (float, int) and np.isfinite(v) for v in scenario.values()),
            "Invalid physical latent",
        )
        for name in dict.fromkeys(slot.original + slot.improved):
            episode = Episode(
                version,
                OPPONENTS[version][slot.stratum],
                sid,
                CONTROLLERS.index(name),
                rng["episode_shot"],
                rng["policy_action"],
            )
            identity = CollectionIdentity(
                manifest["source_commit"],
                factory.sha256,
                digest(canonical([name, manifest["controllers"][name]["sha256"]])),
                episode,
                digest(canonical(scenario)),
                episode.key("policy_action"),
            )
            rows.append(
                dict(
                    episode=asdict(episode),
                    controller=name,
                    identity=identity.seal(),
                    split=slot.split,
                    stratum=slot.stratum,
                    reset_seal=identity.reset_seal,
                )
            )
    require(
        len(rows) == 2100 and len({r["identity"] for r in rows}) == 2100,
        "Union assignment",
    )
    return manifest, slots, rows


def _vector(x, shape):
    a = np.asarray(x)
    require(
        a.dtype == np.float32 and a.shape == shape and np.isfinite(a).all(),
        "Public vector",
    )
    return a.copy()


def _record_episode(env, assignment, policy, classify, index):
    ep = Episode(**assignment["episode"])
    obs, reset = env.reset(seed=ep.physical_id, options={"scenario_id": ep.physical_id})
    require(reset["scenario_id"] == ep.physical_id, "Physical reset mismatch")
    witness = reset["final_reset"]
    require(
        witness["episode"] == asdict(ep)
        and witness["policy_key"] == ep.key("policy_action")
        and witness["shot_key"] == ep.key("episode_shot")
        and witness["scenario_sha256"]
        == digest(canonical(witness["scenario"]))
        == assignment["reset_seal"],
        "Reset latent or stream mismatch",
    )
    rows = []
    for step in range(DESIGN["max_steps_per_episode"]):
        incoming = _vector(obs, (14,))
        action = _vector(policy(incoming.copy()), (2,))
        require((abs(action) <= 1).all(), "Submitted command outside native bounds")
        obs, reward, term, trunc, info = env.step(action.copy())
        done = term or trunc
        successor = _vector(
            (
                info.get("terminal_observation", info.get("final_observation", obs))
                if done
                else obs
            ),
            (14,),
        )
        if done:
            final = info["final_terminal"]
            true_successor = np.asarray(final["terminal_observation"], dtype=np.float32)
            require(
                np.array_equal(successor, true_successor),
                "Conflicting terminal successor",
            )
            successor = _vector(true_successor, (14,))
            detail = classify(final["detail"], term, trunc)
        else:
            detail = "ongoing"
        rows.append(
            (
                index,
                step,
                incoming,
                action,
                bounded_action(action),
                reward,
                successor,
                term,
                trunc,
                incoming[12],
                successor[12] > incoming[12],
                CLASSES.index(detail),
            )
        )
        if done:
            result = np.array(rows, dtype=ROW)
            _validate_rows(result, index)
            evidence = dict(
                release=final["release"],
                detail=final["detail"],
                native_outcome=final["native_info"]["outcome"],
                on_target=final["on_target"],
                terminal_observation=successor.tolist(),
            )
            _check_witness(result, evidence)
            return result, evidence
    raise ValueError("Missing terminal successor within horizon")


def _check_witness(rows, evidence):
    end = rows[-1]
    outcome = CLASSES[end["terminal_class"]]
    native = evidence["native_outcome"]
    if native == "interception":
        require(evidence["release"] is None, "Interception after release")
    if native == "save":
        require(evidence["release"] is not None, "Save before release")
        require(type(evidence["on_target"]) is bool, "Missing shot classification")
        observed = "on_target_save" if evidence["on_target"] else "off_target_contact"
    else:
        observed = "natural_miss" if native == "miss" else native
    detail = "pre_release_interception" if observed == "interception" else observed
    require(
        outcome == observed and evidence["detail"] == detail,
        "Terminal witness mismatch",
    )
    require(
        np.array_equal(evidence["terminal_observation"], end["next_obs"]),
        "Terminal successor mismatch",
    )
    ticks = np.flatnonzero(rows["release"])
    if evidence["release"] is None:
        require(not len(ticks), "Missing release witness")
    else:
        require(
            ticks.tolist() == [evidence["release"]["steps"]], "Release step mismatch"
        )


def _validate_rows(rows, index):
    n = len(rows)
    require(
        0 < n <= DESIGN["max_steps_per_episode"]
        and (rows["episode"] == index).all()
        and np.array_equal(rows["step"], np.arange(n)),
        "Episode row identities",
    )
    obs, nxt, actions = rows["obs"], rows["next_obs"], rows["action"]
    require(
        all(np.isfinite(x).all() for x in (obs, nxt, actions))
        and (abs(actions) <= 1).all(),
        "Nonfinite or out-of-range submitted command",
    )
    require(
        obs[0, 12] == 0
        and np.array_equal(nxt[:-1], obs[1:])
        and np.isin(obs[:, 12], (0, 1)).all()
        and np.isin(nxt[:, 12], (0, 1)).all()
        and (nxt[:, 12] >= obs[:, 12]).all()
        and np.array_equal(rows["phase"], obs[:, 12])
        and np.array_equal(rows["release"], nxt[:, 12] > obs[:, 12]),
        "Phase or successor",
    )
    # The native projection uses scalar np.linalg.norm per command.
    projected = actions.astype(np.float64)
    projected /= np.maximum(1.0, np.linalg.norm(projected, axis=1))[:, None]
    require(
        np.allclose(rows["projected"], projected, rtol=2e-15, atol=0),
        "Applied projection",
    )
    term, trunc = rows["terminated"], rows["truncated"]
    require(
        not np.any(term[:-1] | trunc[:-1]) and term[-1] != trunc[-1], "Terminal flags"
    )
    code = int(rows["terminal_class"][-1])
    require(
        0 < code < len(CLASSES) and not rows["terminal_class"][:-1].any(),
        "Terminal class",
    )
    outcome = CLASSES[code]
    reward = 0 if outcome == "truncated" else -1 if outcome == "goal" else 1
    require(
        bool(trunc[-1]) == (outcome == "truncated")
        and rows["reward"][-1] == reward
        and not rows["reward"][:-1].any(),
        "Sparse reward or truncation mismatch",
    )


def collect(
    plan: Artifact, *, factory: Factory, run: Execution, output_root: str
) -> Artifact:
    """R7 supplies the counted factory and owns all reset, step and termination debits."""
    from .final_controllers import classify, fixed

    root = custody_root(output_root)
    binding = _registered_plan(root, plan, run)
    assignment = Artifact(**binding["assignment"])
    meta, _, assigned = _assignments(root, assignment)
    require(meta["source_commit"] == run._spec["source_commit"], "Collection source")
    version = meta["version"]
    folder = safe_path(root, f"collection/{version}")
    with stage(
        root,
        folder,
        binding,
        run,
        {
            "plan": plan,
            "assignment": assignment,
            "rng_manifest": Artifact(**meta["rng"]),
        },
    ) as outputs:
        episodes = []
        before = run.per_cell[binding["cell"]].copy()
        path = folder / "rows.bin"
        cursor = (Episode(**r["episode"]) for r in assigned)
        env = factory(version, assignment=cursor.__next__)
        try:
            with path.open("xb") as stream:
                for i, row in enumerate(assigned):
                    ep = Episode(**row["episode"])
                    policy = fixed(
                        row["controller"], policy_key=ep.key("policy_action")
                    )
                    data, witness = _record_episode(env, row, policy, classify, i)
                    payload = data.tobytes()
                    stream.write(payload)
                    episodes.append(
                        dict(
                            row,
                            length=len(data),
                            scientific_sha256=array_hash(
                                {k: data[k] for k in ROW.names}
                            ),
                            witness=witness,
                            raw_sha256=digest(canonical(witness) + b"\n" + payload),
                        )
                    )
                require(next(cursor, None) is None, "Factory missed its assigned reset")
        finally:
            env.close()
        actual = run.per_cell[binding["cell"]]
        for key, total in (
            ("attempted_resets", len(episodes)),
            ("completed_episodes", len(episodes)),
            ("collection_steps", sum(e["length"] for e in episodes)),
        ):
            require(
                actual[key] - before[key] == total, f"Counted factory mismatch: {key}"
            )
        result = save(
            root,
            folder / "collection.json",
            dict(
                schema="football-final-union/v1",
                version=version,
                plan=asdict(plan),
                assignment=asdict(assignment),
                row_dtype=ROW.descr,
                classes=CLASSES,
                data=asdict(reference(root, path)),
                episodes=episodes,
            ),
        )
        outputs["collection"] = asdict(result)
        outputs["rows"] = asdict(reference(root, path))
    return result


def _read_union(root, collection, assignment):
    record = read_json(root, collection)
    meta, slots, assigned = _assignments(root, assignment)
    require(
        record["schema"] == "football-final-union/v1"
        and record["version"] == meta["version"]
        and record["assignment"] == asdict(assignment)
        and canonical(record["row_dtype"]) == canonical(ROW.descr)
        and tuple(record["classes"]) == CLASSES,
        "Collection binding",
    )
    plan = read_json(root, Artifact(**record["plan"]))
    require(
        plan["assignment"] == asdict(assignment), "Collection plan assignment mismatch"
    )
    raw = read_bytes(root, Artifact(**record["data"]))
    packed = np.frombuffer(raw, dtype=ROW)
    episodes, offset = [], 0
    for i, (expected, actual) in enumerate(
        zip(assigned, record["episodes"], strict=True)
    ):
        length = actual["length"]
        integer(length, 1)
        data = packed[offset : offset + length]
        witness = actual["witness"]
        require(
            len(data) == length
            and actual
            == dict(
                expected,
                length=length,
                scientific_sha256=array_hash({k: data[k] for k in ROW.names}),
                witness=witness,
                raw_sha256=digest(canonical(witness) + b"\n" + data.tobytes()),
            ),
            "Raw episode identity, digest or split",
        )
        _validate_rows(data, i)
        _check_witness(data, witness)
        episodes.append(data)
        offset += length
    require(offset == len(packed), "Unassigned trailing rows")
    return meta, slots, assigned, episodes


def _derive(meta, slots, assigned, episodes, recipe, collection, assignment):
    """Rebuild both partitions and their coverage directly from authenticated raw transitions."""
    selected = []
    splits = {}
    lookup = {
        (r["episode"]["physical_id"], r["controller"]): i
        for i, r in enumerate(assigned)
    }
    starts = list(dict.fromkeys(r["episode"]["physical_id"] for r in assigned))
    for slot, sid in zip(slots, starts, strict=True):
        selected.extend(lookup[sid, name] for name in getattr(slot, recipe))
    controllers = CONTROLLERS if recipe == "original" else DESIGN["improved_pair"]
    coverage, row_seals = {}, {}
    for split, count in (("train", 1200), ("validation", 300)):
        indices = [i for i in selected if assigned[i]["split"] == split]
        require(len(indices) == count, "View episode census")
        groups = [
            dict(
                positive=0,
                negative=0,
                active=0,
                controllers={
                    c: dict(episodes=0, possession_rows=0, flight_rows=0)
                    for c in controllers
                },
            )
            for _ in range(2)
        ]
        interceptions = 0
        for i in indices:
            rows, a = episodes[i], assigned[i]
            group = groups[a["stratum"]]
            cell = group["controllers"][a["controller"]]
            outcome = CLASSES[rows["terminal_class"][-1]]
            reward = rows["reward"][-1]
            group["positive"] += int(reward > 0)
            group["negative"] += int(reward < 0)
            group["active"] += int(outcome in ACTIVE)
            interceptions += int(outcome == "interception")
            cell["episodes"] += 1
            flight = int(rows["phase"].sum())
            cell["flight_rows"] += flight
            cell["possession_rows"] += len(rows) - flight
        coverage[split] = dict(opponents=groups, interceptions=interceptions)
        validate_coverage(
            coverage[split],
            split,
            DESIGN["coverage"],
            version=meta["version"],
            controllers=controllers,
        )
        packed = np.concatenate([episodes[i] for i in indices])
        # np.concatenate on structured arrays can change byte order on big-endian hosts.
        arrays = {
            k: np.ascontiguousarray(packed[k], dtype=ROW[k].base) for k in ROW.names
        }
        splits[split] = arrays
        row_seals[split] = dict(
            rows=len(packed),
            expanded_sha256=array_hash(arrays),
            ordered_rows_sha256=array_hash({k: arrays[k] for k in ("episode", "step")}),
            episodes_sha256=digest(
                canonical([assigned[i]["identity"] for i in indices])
            ),
        )
    manifest = dict(
        schema="football-final-view/v1",
        version=meta["version"],
        recipe=recipe,
        assignment=asdict(assignment),
        collection=asdict(collection),
        episodes=selected,
        splits=row_seals,
        coverage=coverage,
        controllers=meta["controllers"],
        sampler="uniform_row" if recipe == "original" else "uniform_episode_then_row",
        probabilities_sha256=array_hash(
            {"p": probabilities(splits["train"]["episode"], recipe)}
        ),
    )
    return manifest, splits["train"]


def probabilities(episode, recipe):
    if recipe == "original":
        return np.full(len(episode), 1 / len(episode), dtype="<f8")
    require(recipe == "improved", "Unknown sampler")
    _, inv, counts = np.unique(episode, return_inverse=True, return_counts=True)
    return np.asarray(1.0 / (len(counts) * counts[inv]), dtype="<f8")


def freeze_views(
    collection: Artifact, assignment_manifest: Artifact, *, output_root: str
) -> tuple[Artifact, Artifact]:
    root = custody_root(output_root)
    union = _read_union(root, collection, assignment_manifest)
    pair = [
        _derive(*union, recipe, collection, assignment_manifest)[0]
        for recipe in ("original", "improved")
    ]
    require(
        len(set(pair[0]["episodes"]) & set(pair[1]["episodes"])) == 900, "Reuse census"
    )
    directory = safe_path(root, "views/" + union[0]["version"])
    directory.mkdir(parents=True, exist_ok=False)
    refs = []
    for view in pair:
        folder = directory / view["recipe"]
        folder.mkdir()
        refs.append(save(root, folder / "view.json", view))
    return tuple(refs)


def read_view(view: Artifact, *, version, recipe, output_root):
    root = custody_root(output_root)
    given = read_json(root, view)
    collection, assignment = (
        Artifact(**given[k]) for k in ("collection", "assignment")
    )
    union = _read_union(root, collection, assignment)
    expected, train = _derive(*union, recipe, collection, assignment)
    require(
        expected["version"] == version and canonical(given) == canonical(expected),
        "View differs from independently reconstructed census or sampler",
    )
    return train


def prefit_rows(view: Artifact, *, version, output_root):
    """Training rows only. R2 uses uniform indices into obs/action, independent of offline sampling."""
    return read_view(view, version=version, recipe="improved", output_root=output_root)


# The historical source is in Git. These two pins authenticate its stored bytes
# and the expanded, training-only timing sample without reopening the full pool.
PILOT_SOURCE_COMMIT = "27527610ce9f31cf62d5ba95ccd2f526e74a1114"
PILOT_SOURCE_NPZ = "9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2"
PILOT_EXPANDED = "90adc261293b8c895466efd99164bf9a004aecc3ea01afef46496a996458336e"


def pilot_prefit_rows(view: Artifact, *, version, output_root):
    """Return the same historical V1 timing rows on either registered pilot deployment."""
    from io import BytesIO
    from ..offline_data import SCHEMA

    root = custody_root(output_root)
    manifest = read_json(root, view)
    fields(
        manifest,
        (
            "schema",
            "source_commit",
            "source_version",
            "source_npz_sha256",
            "expanded_sha256",
            "rows",
            "data",
        ),
    )
    require(
        version in OPPONENTS
        and manifest["schema"] == "football-f2-pilot-view/v1"
        and manifest["source_commit"] == PILOT_SOURCE_COMMIT
        and manifest["source_version"] == "v1"
        and manifest["source_npz_sha256"] == PILOT_SOURCE_NPZ
        and manifest["expanded_sha256"] == PILOT_EXPANDED,
        "Unrecognized compact pilot provenance",
    )
    with np.load(
        BytesIO(read_bytes(root, Artifact(**manifest["data"]))), allow_pickle=False
    ) as archive:
        fields(dict.fromkeys(archive.files), (*SCHEMA, "source_row"))
        rows = dict(archive)
    require(
        array_hash(rows) == PILOT_EXPANDED
        and len(rows["obs"]) == manifest["rows"]
        and (rows["split"] == 0).all()
        and (np.diff(rows["source_row"]) > 0).all(),
        "Compact pilot rows differ from the frozen training sample",
    )
    return rows
