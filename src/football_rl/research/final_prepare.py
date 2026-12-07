"""Prepare immutable R5 inputs. This module cannot issue a grant or run an environment or fit.

python -m football_rl.research.final_prepare --root CUSTODY pilot-view --npz results/m4_dataset/transitions.npz
python -m football_rl.research.final_prepare --root CUSTODY collection --spec collection-inputs.json
python -m football_rl.research.final_prepare --root CUSTODY freeze --spec collected-refs.json
python -m football_rl.research.final_prepare --root CUSTODY fit --spec fit-inputs.json

JSON spec keys match the corresponding function's arguments (omit output_root).
Refs are {path,sha256} within CUSTODY. freeze takes collection and assignment refs.
stdout is the Artifact, pair of Artifacts, or Fit to pass to the registered runner.
"""

import argparse
from dataclasses import asdict
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import final_data as data
from .final_contract import Artifact, Fit
from .protocol import canonical, digest, fields, safe_path
from ..offline_data import array_hash, require


def _put(root, name, payload):
    """Publish complete immutable bytes; a retry must match the existing file."""
    path = safe_path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(payload)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(
                path.read_bytes() == payload,
                f"Prepared path already has different bytes: {name}",
            )
    return Artifact(name, digest(payload))


def prepare_pilot_view(historical_npz, *, output_root):
    """Select the two lowest shared training starts per opponent, using whole Greedy/Rush episodes."""
    root = data.custody_root(output_root)
    raw = Path(historical_npz).read_bytes()
    require(
        digest(raw) == data.PILOT_SOURCE_NPZ, "Unrecognized historical dataset bytes"
    )
    with np.load(BytesIO(raw), allow_pickle=False) as source:
        train = source["split"] == 0
        opponent, behavior, sid = (
            source[k] for k in ("opponent", "behavior", "scenario_id")
        )
        starts = []
        for stratum in (0, 1):
            group = train & (opponent == stratum)
            shared = np.intersect1d(
                sid[group & (behavior == 0)], sid[group & (behavior == 1)]
            )
            require(len(shared) >= 2, "Missing common training starts")
            starts.extend(shared[:2])
        idx = np.flatnonzero(
            train & np.isin(sid, starts) & np.isin(behavior, (0, 1))
        ).astype("<i8")
        rows = {k: source[k][idx] for k in source.files}
    rows["source_row"] = idx
    require(
        len(np.unique(rows["episode"])) == 8
        and array_hash(rows) == data.PILOT_EXPANDED,
        "Unexpected expanded historical sample",
    )
    buf = BytesIO()
    np.savez_compressed(buf, **rows)
    packed = _put(root, "pilot-input/rows.npz", buf.getvalue())
    view = dict(
        schema="football-f2-pilot-view/v1",
        source_version="v1",
        source_commit=data.PILOT_SOURCE_COMMIT,
        source_npz_sha256=data.PILOT_SOURCE_NPZ,
        expanded_sha256=data.PILOT_EXPANDED,
        rows=len(idx),
        data=asdict(packed),
    )
    return _put(root, "pilot-input/view.json", canonical(view))


def prepare_collection(
    version,
    *,
    starts,
    rng_manifest,
    factory,
    controllers,
    source_commit,
    config,
    driver,
    runtime,
    output_root,
    cell=None,
):
    """Bind the issuer's ordered 750 starts and controller sources. No IDs or seeds are generated."""
    require(version in data.OPPONENTS, "Invalid collection version")
    root = data.custody_root(output_root)
    refs = (
        starts,
        rng_manifest,
        factory,
        config,
        driver,
        runtime,
        *controllers.values(),
    )
    for ref in refs:
        ref.verified_path(root)
    fields(controllers, data.CONTROLLERS)
    assignment = dict(
        schema="football-final-demo-assignment/v1",
        version=version,
        source_commit=source_commit,
        starts=asdict(starts),
        rng=asdict(rng_manifest),
        factory=asdict(factory),
        controllers={k: asdict(v) for k, v in controllers.items()},
    )
    encoded = canonical(assignment)
    prefix = f"r5-plans/collection/{version}"
    assigned = _put(root, f"{prefix}/assignment-{digest(encoded)}.json", encoded)
    data._assignments(root, assigned)
    plan = dict(
        cell=cell if cell is not None else "demo-" + version,
        assignment=asdict(assigned),
        scope="f1-production",
        config=asdict(config),
        driver=asdict(driver),
        runtime=asdict(runtime),
    )
    encoded = canonical(plan)
    return _put(root, f"{prefix}/plan-{digest(encoded)}.json", encoded), assigned


def prepare_fit(
    algorithm,
    block,
    condition,
    *,
    views,
    environments,
    rng_manifest,
    config,
    driver,
    runtime,
    output_root,
    scope="f1-production",
):
    """Bind a factorial cell to frozen artifacts and registered block seeds, without fitting."""
    from .final_offline import _rng_block

    require(
        scope in ("f1-pilot", "f1-production") and algorithm in ("bc", "iql"),
        "Unknown offline scope or algorithm",
    )
    root = data.custody_root(output_root)
    pilot = scope == "f1-pilot"
    fields(views, ("B", "D") if pilot else data.DESIGN["conditions"])
    fields(environments, data.OPPONENTS)
    require(
        condition in views and type(block) is int and 0 <= block < (1 if pilot else 3),
        "Unassigned fit",
    )
    version, _ = data.DESIGN["conditions"][condition]
    for ref in (
        rng_manifest,
        config,
        driver,
        runtime,
        *views.values(),
        *environments.values(),
    ):
        ref.verified_path(root)
    _rng_block(root, rng_manifest, block, pilot=pilot)
    if pilot:
        require(
            views["B"] == views["D"],
            "Pilot inputs must be shared by timing deployments",
        )
        data.pilot_prefit_rows(views[condition], version=version, output_root=root)
    else:
        for arm, (env, recipe) in data.DESIGN["conditions"].items():
            view = data.read_json(root, views[arm])
            require(
                (view["schema"], view["version"], view["recipe"])
                == ("football-final-view/v1", env, recipe),
                "Incorrect frozen production view",
            )
    cell = f"{algorithm}.{block}.{condition}"
    plan = dict(
        cell=cell,
        scope=scope,
        offline_batches=8 if pilot else 5000,
        views={k: asdict(v) for k, v in views.items()},
        environments={k: asdict(v) for k, v in environments.items()},
        rng_manifest=asdict(rng_manifest),
        config=asdict(config),
        driver=asdict(driver),
        runtime=asdict(runtime),
    )
    raw = canonical(plan)
    execution = _put(root, f"r5-plans/{scope}/{cell}-{digest(raw)}.json", raw)
    return Fit(
        algorithm,
        block,
        condition,
        environments[version],
        rng_manifest,
        views[condition],
        execution,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", required=True, type=Path)
    sub = parser.add_subparsers(dest="op", required=True)
    sub.add_parser("pilot-view").add_argument("--npz", required=True, type=Path)
    for op in ("collection", "freeze", "fit"):
        sub.add_parser(op).add_argument("--spec", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.op == "pilot-view":
        result = prepare_pilot_view(args.npz, output_root=args.root)
    else:
        spec = json.loads(args.spec.read_bytes())
        for k in (
            "starts",
            "rng_manifest",
            "factory",
            "config",
            "driver",
            "runtime",
            "collection",
            "assignment",
        ):
            if k in spec:
                spec[k] = Artifact(**spec[k])
        for k in ("controllers", "views", "environments"):
            if k in spec:
                spec[k] = {name: Artifact(**value) for name, value in spec[k].items()}
        if args.op == "freeze":
            result = data.freeze_views(
                spec["collection"], spec["assignment"], output_root=args.root
            )
        elif args.op == "fit":
            result = prepare_fit(output_root=args.root, **spec)
        else:
            result = prepare_collection(output_root=args.root, **spec)
    print(
        json.dumps(
            (
                [asdict(ref) for ref in result]
                if isinstance(result, tuple)
                else asdict(result)
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
