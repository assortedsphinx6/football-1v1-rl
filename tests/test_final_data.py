"""Public adapter fixtures. manufactured_views(absolute_root, version) creates synthetic views.

Only the Gym-shaped manufactured frame generator below is used. Physical IDs are
inert labels. It never asks a scenario generator, keeper policy or simulator for data.
"""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import sys
import subprocess
from unittest.mock import patch

import numpy as np
import pytest
from football_rl.research.lifecycle import Execution

from football_rl.research import final_data as d
from football_rl.research.final_contract import Artifact, dataset_slots
from football_rl.research.protocol import canonical, digest


FIXTURE_SOURCE = subprocess.check_output(
    ["git", "-C", d.ROOT, "rev-parse", "HEAD"], text=True
).strip()


class ManufacturedRun(Execution):
    """Real native debit journal with manufactured, bounded inputs only."""

    def __init__(self, root, plan):
        binding = d.read_json(root, plan)
        cell = binding["cell"]
        folder = root / ("fixture-run-" + cell)
        folder.mkdir()
        limits = dict.fromkeys(d.DESIGN["receipt_schema"]["counts"], 0)
        limits.update(
            attempted_resets=2100,
            completed_episodes=2100,
            collection_steps=6300,
            offline_rows=256,
            actor_updates=2,
            value_updates=2,
            joint_critic_updates=2,
        )
        spec = dict(
            source_commit=FIXTURE_SOURCE,
            inputs={plan.path: plan.sha256},
            kind="fixture",
            cells={cell: dict(limits=limits)},
            limits=limits,
            wall_seconds=180,
            min_free_bytes=0,
        )
        super().__init__(SimpleNamespace(spec=spec), folder)
        inputs = {k: binding[k] for k in ("driver", "config")}
        if "assignment" in binding:
            assignment = Artifact(**binding["assignment"])
            meta, _, rows = d._assignments(root, assignment)
            version = meta["version"]
            domains = d.read_json(root, Artifact(**meta["rng"]))
            schedule = [
                dict(
                    physical_id=r["episode"]["physical_id"],
                    ordinal=i,
                    occurrence=r["episode"]["occurrence"],
                    opponent=r["episode"]["opponent"],
                    controller=r["controller"],
                    stratum=r["stratum"],
                    split=r["split"],
                    latent_sha256=r["reset_seal"],
                )
                for i, r in enumerate(rows)
            ]
            inputs.update(
                plan=asdict(plan),
                assignment=asdict(assignment),
                rng_manifest=meta["rng"],
            )
            spec_cell = dict(
                stage="collection",
                version=version,
                schedule=schedule,
                domains=domains,
                exact=dict(attempted_resets=2100, completed_episodes=2100),
                required_outputs=["collection", "rows", "usage"],
            )
        else:
            algorithm, block, condition = cell.split(".")
            version = d.DESIGN["conditions"][condition][0]
            inputs.update(
                execution_plan=asdict(plan),
                environment_seal=binding["environments"][version],
                rng_manifest=binding["rng_manifest"],
                dataset_view=binding["views"][condition],
            )
            spec_cell = dict(
                stage="offline",
                version=version,
                schedule=[],
                algorithm=algorithm,
                block=int(block),
                condition=condition,
                domains={"offline_row": digest(b"fixture rows")},
                exact=dict(offline_rows=256, actor_updates=2),
                required_outputs=["checkpoint", "fit", "usage"],
            )
        spec_cell.update(
            format="r7-native",
            inputs=inputs,
            limits=limits,
            resource_limits=dict(wall_seconds=180, output_bytes=2**29),
        )
        registration = d.save(
            root,
            folder / "registration.json",
            dict(
                schema="football-f1-host-registration/v1",
                scope="manufactured",
                status="registered",
                allocation="synthetic-only-" + cell,
                source_commit=FIXTURE_SOURCE,
                runtime_sha256=binding["runtime"]["sha256"],
                host_id="fixture",
                cells={cell: spec_cell},
                physical_ids={"fixture": [0, 750]} if "assignment" in binding else {},
                namespace={"fixture": [0, 750]},
            ),
        )
        self.final_context = dict(
            host_id="fixture",
            claim_id="fixture-" + cell,
            runtime_sha256=binding["runtime"]["sha256"],
            registration_sha256=registration.sha256,
            release_sha256=digest(b"manufactured"),
        )


def input_ref(root, name, value):
    path = root / name
    if path.exists():
        assert path.read_bytes() == canonical(value)
        return d.reference(root, path)
    return d.save(root, path, value)


def manufactured_plan(root, version):
    slots = list(dataset_slots(d.DESIGN))
    scenario = dict(
        start_x=1.0,
        start_y=0.0,
        dribble_speed=1.0,
        shot_speed=2.0,
        release_distance=1.0,
        target_y=0.0,
    )
    starts = [
        dict(
            stratum=s.stratum,
            split=s.split,
            ordinal=s.ordinal,
            physical_id=i,
            scenario=scenario,
        )
        for i, s in enumerate(slots)
    ]
    registry = input_ref(root, "manufactured-starts.json", starts)
    rng = input_ref(
        root, "demo-domains.json", dict(episode_shot="a" * 64, policy_action="b" * 64)
    )
    controls = {k: asdict(input_ref(root, k + ".json", [k])) for k in d.CONTROLLERS}
    factory = input_ref(root, f"factory-{version}.json", dict(manufactured=version))
    assignment = input_ref(
        root,
        f"assignment-{version}.json",
        dict(
            schema="football-final-demo-assignment/v1",
            version=version,
            starts=asdict(registry),
            controllers=controls,
            rng=asdict(rng),
            source_commit=FIXTURE_SOURCE,
            factory=asdict(factory),
        ),
    )
    runtime = input_ref(root, "runtime.json", dict(fixture=True))
    plan = input_ref(
        root,
        f"plan-{version}.json",
        dict(
            cell="demo-" + version,
            assignment=asdict(assignment),
            driver=asdict(factory),
            config=asdict(input_ref(root, "config.json", d.DESIGN)),
            runtime=asdict(runtime),
        ),
    )
    return plan, assignment, scenario


class Frames:
    def __init__(self, assignment, scenario, run, cell, miss_stratum=False):
        self.take, self.scenario = assignment, scenario
        self.run, self.cell, self.miss_stratum = run, cell, miss_stratum

    def reset(self, *, seed, options):
        ep = self.take()
        assert seed == options["scenario_id"] == ep.physical_id
        with self.run.debit(self.cell, attempted_resets=1):
            self.event("assigned", episode=digest(canonical(asdict(ep))))
            witness = dict(
                episode=asdict(ep),
                scenario=self.scenario,
                scenario_sha256=digest(canonical(self.scenario)),
                shot_key=ep.key("episode_shot"),
                policy_key=ep.key("policy_action"),
            )
            self.event("reset", witness=witness)
        self.t = 0
        self.case = (
            "interception",
            "goal",
            "on_target_save",
            "natural_miss",
            "off_target_contact",
            "truncated",
        )[seed % 6]
        if (
            self.miss_stratum
            and ep.opponent == "pressure_actual"
            and self.case in d.ACTIVE
        ):
            self.case = "natural_miss"
        self.length = 1 if self.case == "interception" else 2 + (seed % 2)
        self.obs = np.zeros(14, np.float32)
        # The policy sees only a public frame. These values need no native state.
        self.obs[0] = (seed % 5) / 5
        return self.obs.copy(), dict(scenario_id=seed, final_reset=witness)

    def event(self, name, **kwargs):
        path = self.run.outputs / (
            "final-events-" + digest(canonical(self.cell)) + ".jsonl"
        )
        with path.open("ab") as file:
            file.write(canonical(dict(event=name, cell=self.cell, **kwargs)) + b"\n")

    def step(self, action):
        with self.run.debit(self.cell, collection_steps=1):
            self.t += 1
        self.obs[13] = self.t / 16
        if self.case != "interception":
            self.obs[12] = 1
        done = self.t == self.length
        if not done:
            return self.obs.copy(), 0.0, False, False, {}
        with self.run.debit(self.cell, completed_episodes=1):
            self.event("terminal", outcome=self.case)
        detail = (
            "pre_release_interception" if self.case == "interception" else self.case
        )
        trunc = self.case == "truncated"
        reward = 0.0 if trunc else -1.0 if self.case == "goal" else 1.0
        native = {
            "on_target_save": "save",
            "off_target_contact": "save",
            "natural_miss": "miss",
        }.get(self.case, self.case)
        witness = dict(
            detail=detail,
            terminal_observation=self.obs.tolist(),
            native_info=dict(outcome=native),
            release=None if self.case == "interception" else {"steps": 0},
            on_target=self.case == "on_target_save",
        )
        # Simulate a vector wrapper returning the *next reset* as the ordinary observation.
        return (
            np.full(14, -7, np.float32),
            reward,
            not trunc,
            trunc,
            dict(terminal_observation=self.obs.copy(), final_terminal=witness),
        )

    def close(self):
        pass


def manufactured_collection(root, version, *, miss_stratum=False):
    root = Path(root)
    plan, assignment, scenario = manufactured_plan(root, version)
    run = ManufacturedRun(root, plan)
    cell = "demo-" + version
    constructed = []

    def factory(v, *, assignment):
        assert v == version and not constructed
        constructed.append(True)
        return Frames(assignment, scenario, run, cell, miss_stratum)

    def fixed(name, *, policy_key):
        assert name in d.CONTROLLERS and len(policy_key) == 64
        return lambda obs: np.ones(2, np.float32)

    def classify(detail, term, trunc):
        assert term != trunc
        return "interception" if detail == "pre_release_interception" else detail

    with patch.dict(
        sys.modules,
        {
            "football_rl.research.final_controllers": SimpleNamespace(
                fixed=fixed, classify=classify
            )
        },
    ):
        collection = d.collect(plan, factory=factory, run=run, output_root=str(root))
    return collection, assignment


def manufactured_views(absolute_root, version):
    root = Path(absolute_root)
    collection, assignment = manufactured_collection(root, version)
    return d.freeze_views(collection, assignment, output_root=str(root))


@pytest.fixture(scope="module")
def four_views(tmp_path_factory):
    root = tmp_path_factory.mktemp("manufactured-four-views")
    return root, (*manufactured_views(root, "v1"), *manufactured_views(root, "v2"))


def test_assignment_reuse_and_independent_census(four_views):
    root, refs = four_views
    identities = []
    for version, original, improved in (("v1", *refs[:2]), ("v2", *refs[2:])):
        views = [d.read_json(root, ref) for ref in (original, improved)]
        union = d.read_json(root, Artifact(**views[0]["collection"]))
        episodes = union["episodes"]
        assert (
            len(episodes) == 2100
            and len(set(views[0]["episodes"]) & set(views[1]["episodes"])) == 900
        )
        identities.append({r["identity"] for r in episodes})
        for view in views:
            rows = [episodes[i] for i in view["episodes"]]
            counts = Counter(e["controller"] for e in rows)
            assert counts == (
                {"greedy": 600, "rush": 300, "random": 300, "angle": 300}
                if view["recipe"] == "original"
                else {"greedy": 750, "rush": 750}
            )
            for split, n in (("train", 1200), ("validation", 300)):
                part = [e for e in rows if e["split"] == split]
                assert len(part) == n
                for stratum, group in enumerate(view["coverage"][split]["opponents"]):
                    ends = Counter(
                        e["witness"]["detail"] for e in part if e["stratum"] == stratum
                    )
                    assert (
                        group["active"]
                        == ends["pre_release_interception"] + ends["on_target_save"]
                    )
                    assert (
                        group["positive"]
                        == group["active"]
                        + ends["natural_miss"]
                        + ends["off_target_contact"]
                    )
        train = d.prefit_rows(improved, version=version, output_root=root)
        eligible = [i for i in views[1]["episodes"] if episodes[i]["split"] == "train"]
        assert list(dict.fromkeys(train["episode"])) == eligible
        assert np.all(train["action"] == 1) and np.allclose(train["projected"], 2**-0.5)
        assert not (train["next_obs"] == -7).any()
        assert np.any(train["terminated"]) and np.any(train["truncated"])
        receipt = d.read_json(
            root, d.reference(root, root / "collection" / version / "receipt.json")
        )
        assert (
            receipt["counts"]["attempted_resets"]
            == receipt["counts"]["completed_episodes"]
            == 2100
        )
        assert receipt["counts"]["collection_steps"] == sum(
            e["length"] for e in episodes
        )
    assert not identities[0] & identities[1]


def test_reject_other_recipe_or_version_and_counterfeit_summary(four_views):
    root, (a, b, c, _) = four_views
    with pytest.raises(ValueError, match="View differs"):
        d.prefit_rows(a, version="v1", output_root=root)
    with pytest.raises(ValueError, match="View differs"):
        d.prefit_rows(b, version="v2", output_root=root)
    doc = d.read_json(root, b)
    doc["coverage"]["train"]["opponents"][0]["active"] += 1
    fake = input_ref(root, "fake-view.json", doc)
    with pytest.raises(ValueError, match="View differs"):
        d.prefit_rows(fake, version="v1", output_root=root)


def test_coverage_failure_keeps_union(tmp_path):
    ref, assignment = manufactured_collection(tmp_path, "v2", miss_stratum=True)
    with pytest.raises(ValueError, match="active-defense"):
        d.freeze_views(ref, assignment, output_root=tmp_path)
    assert ref.verified_path(tmp_path).is_file() and not (tmp_path / "views").exists()


def test_start_split_leakage_rejected_before_factory(tmp_path):
    _, assignment, _ = manufactured_plan(tmp_path, "v1")
    manifest = d.read_json(tmp_path, assignment)
    starts = d.read_json(tmp_path, Artifact(**manifest["starts"]))
    starts[300]["physical_id"] = starts[0]["physical_id"]
    manifest["starts"] = asdict(input_ref(tmp_path, "leak.json", starts))
    with pytest.raises(ValueError, match="split leakage"):
        d._assignments(tmp_path, input_ref(tmp_path, "leak-assignment.json", manifest))


def test_replayed_row_bytes_and_reuse_split_are_authenticated(four_views):
    root, refs = four_views
    view = d.read_json(root, refs[0])
    record = d.read_json(root, Artifact(**view["collection"]))
    record["episodes"][0]["split"] = "validation"
    with pytest.raises(ValueError, match="Raw episode identity"):
        d._read_union(
            root,
            input_ref(root, "split-swap.json", record),
            Artifact(**view["assignment"]),
        )
    rows = d.read_bytes(root, Artifact(**record["data"]))
    path = root / "tampered-rows.bin"
    path.write_bytes(rows[:-1] + bytes([rows[-1] ^ 1]))
    record["data"]["path"] = path.name
    with pytest.raises(ValueError, match="Custody digest"):
        d._read_union(
            root,
            input_ref(root, "tampered-collection.json", record),
            Artifact(**view["assignment"]),
        )


@pytest.mark.parametrize(
    "defect, error", [("no_losses", "reward-sign"), ("no_flight", "controller support")]
)
def test_coverage_recounts_signs_and_phase_from_rows(four_views, defect, error):
    root, refs = four_views
    view = d.read_json(root, refs[1])
    collection, assignments = (
        Artifact(**view[k]) for k in ("collection", "assignment")
    )
    meta, slots, roster, episodes = d._read_union(root, collection, assignments)
    changed = []
    for row, episode in zip(roster, episodes, strict=True):
        rows = episode.copy()
        if row["stratum"] == 0 and row["split"] == "validation":
            if defect == "no_losses" and rows["reward"][-1] < 0:
                rows["reward"][-1] = 1
            if defect == "no_flight" and row["controller"] == "rush":
                rows["phase"] = 0
        changed.append(rows)
    with pytest.raises(ValueError, match=error):
        d._derive(meta, slots, roster, changed, "improved", collection, assignments)
