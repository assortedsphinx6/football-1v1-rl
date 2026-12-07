"""Manufactured F1A contract fixtures. No simulator, fit, bank or numerical worker."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pytest

from football_rl.research import final_assessment as reader
from football_rl.research import final_contract as api
from football_rl.research.controllers import phase_action
from football_rl.research.protocol import canonical, digest

ROOT = Path(__file__).resolve().parents[1]
DESIGN = json.loads((ROOT / "configs/final_integration_v1.json").read_bytes())


def pin(label):
    return digest(label.encode())


def test_symbolic_inventory_and_collection_union():
    assert api.inventory(DESIGN) == DESIGN["inventory"]
    assert (
        api.inventory(DESIGN, lost_demo_reuses=1800, additional_ll_encounters=4096)[
            "combined_steps_max"
        ]
        == 18202880 + 5896 * 160
    )
    slots = list(api.dataset_slots(DESIGN))
    assert len(slots) == len(set(slots)) == 750
    for stratum in range(2):
        for split, count in (("train", 300), ("validation", 75)):
            records = [r for r in slots if (r.stratum, r.split) == (stratum, split)]
            assert len(records) == count
            assert len({r.ordinal for r in records}) == count
    assert Counter(c for s in slots for c in s.original) == dict(
        greedy=600, rush=300, angle=300, random=300
    )
    assert Counter(c for s in slots for c in s.improved) == dict(greedy=750, rush=750)
    assert sum(len(set(s.original) & set(s.improved)) for s in slots) == 900
    with pytest.raises(PermissionError):
        api.run_assessment(
            None,
            factory=lambda: pytest.fail("constructed a worker"),
            run=None,
            output_root="unused",
        )


def test_repeated_latents_distinct_streams_and_exact_reuse():
    episode = api.Episode(
        "v2", "pressure_actual", 0, 0, pin("fixture-shot"), pin("fixture-policy")
    )
    key = episode.key("episode_shot")
    assert key != episode.key("policy_action")
    assert key != replace(episode, occurrence=1).key("episode_shot")
    assert key == replace(episode, opponent="fixed_actual").key("episode_shot")
    with pytest.raises(ValueError):
        replace(episode, opponent="pressure_risk")
    with pytest.raises(ValueError):
        replace(episode, policy_domain=episode.shot_domain)
    identity = api.CollectionIdentity(
        "a" * 40, pin("factory"), pin("rush"), episode, pin("reset"), pin("rng")
    )
    for name, value in (
        ("controller", pin("greedy")),
        ("source", "b" * 40),
        ("episode", replace(episode, occurrence=1)),
        ("reset_seal", pin("other")),
        ("environment", pin("changed")),
        ("policy_rng", pin("noise")),
    ):
        assert identity.seal() != replace(identity, **{name: value}).seal()


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_prefit_parameter_and_output_scale_are_separate(algorithm):
    before = {
        k: pin(k)
        for k in (
            "critic",
            "native_optimizer",
            "native_rng",
            "scale_parameters",
            "target_critic",
            "temperature",
            "replay",
            "actor_mean",
            "scale_outputs",
        )
    }
    after = dict(
        before,
        actor_mean=pin("changed mean"),
        supervised_updates=2000,
        supervised_rows=256000,
    )
    if algorithm == "sac":
        after["scale_outputs"] = pin("same scale head receives different latent")
    api.check_prefit(algorithm, before, after, 2000)
    for name in (
        "scale_parameters",
        "native_optimizer",
        "critic",
        "temperature" if algorithm == "sac" else "scale_outputs",
    ):
        with pytest.raises(ValueError):
            api.check_prefit(
                algorithm, before, dict(after, **{name: pin("tamper")}), 2000
            )
    api.check_prefit(
        algorithm, before, dict(before, supervised_updates=0, supervised_rows=0), 0
    )


def test_coverage_misses_cannot_supply_active_defense():
    names = ["greedy", "rush"]
    controllers = {
        n: dict(episodes=60, possession_rows=10, flight_rows=10) for n in names
    }
    group = dict(positive=10, negative=10, active=10, controllers=controllers)
    census = dict(interceptions=10, opponents=[group, deepcopy(group)])

    def check():
        api.validate_coverage(
            census, "train", DESIGN["coverage"], version="v2", controllers=names
        )

    check()
    group["active"] = 0
    with pytest.raises(ValueError, match="active-defense"):
        check()
    group["active"] = 10
    controllers["rush"]["flight_rows"] = 9
    with pytest.raises(ValueError, match="controller support"):
        check()


def test_release_action_belongs_to_possession():
    actions = []

    class Frames:
        def reset(self, **kwargs):
            return np.zeros(14, np.float32), {"private": "hidden"}

        def step(self, action):
            actions.append(action.tolist())
            obs = np.zeros(14, np.float32)
            obs[12] = 1
            return obs, int(len(actions) == 2), len(actions) == 2, False, {}

    def policy(obs):
        return phase_action(
            obs,
            lambda _: np.array([1, 0], np.float32),
            lambda _: np.array([0, 1], np.float32),
        )

    step, score, term, trunc, _ = reader._public_episode(
        Frames(), policy, reset_seed=0, physical_id=0
    )
    assert (step, score, term, trunc) == (2, 1, True, False)
    assert actions == [[1, 0], [0, 1]]


def test_partial_work_is_charged():
    caps = dict(
        attempted_resets=2, completed_episodes=2, open_training_episodes=1, steps=320
    )
    used = dict(
        attempted_resets=2, completed_episodes=1, open_training_episodes=0, steps=8
    )
    api.check_resource_receipt(used, caps, completed=False)
    with pytest.raises(ValueError):
        api.check_resource_receipt(used, caps, completed=True)
    with pytest.raises(ValueError):
        api.check_resource_receipt(dict(used, steps=321), caps, completed=False)


@pytest.fixture
def manufactured_panel():
    d = deepcopy(DESIGN)
    d["blocks"] = dict.fromkeys(d["blocks"], 2)
    d["panel_sizes"] = dict(iid=4, held_out=2, diagnostic=2, hybrid_iid_subset=2)
    b = dict(
        schema="football-final-binding/v1",
        design=digest(canonical(d)),
        panels=dict(iid=[0, 1, 2, 3], held_out=[4, 5], diagnostic=[6, 7]),
        excluded_ids=[8],
        streams={
            bank: {role: pin(bank + role) for role in ("episode_shot", "policy_action")}
            for bank in ("iid", "held_out", "diagnostic")
        },
        environments={v: pin(v) for v in d["versions"]},
        policies={},
        registration=pin("fixture-registration"),
        control_seals={
            f"{a}.{i}": pin(f"{a}.{i}")
            for a, n in d["blocks"].items()
            for i in range(n)
        },
    )
    originals = {}
    rows = []
    for case in api.assessment_slots(d):
        name = f"{case.actor}@{case.checkpoint}"
        b["policies"][name] = pin(name)
        if case.actor.startswith("historical."):
            _, algo, n = case.actor.split(".")
            originals[algo, int(n)] = pin(name)
        outcome = "interception" if case.actor.endswith(".D") else "goal"
        rows.append(
            dict(
                case=asdict(case),
                actor_sha256=pin(name),
                factory_sha256=b["environments"][case.version],
                assignment_sha256=digest(canonical(asdict(reader.assignment(case, b)))),
                steps=1,
                outcome=outcome,
                terminated=True,
                truncated=False,
                sparse_return=1 if outcome == "interception" else -1,
                possession_prefix=pin(f"{case.actor}/{case.version}/{case.slot}"),
                observed_flight=False,
            )
        )

    def read():
        return reader.read_assessment(
            d,
            b,
            binding_sha256=digest(canonical(b)),
            rows=rows,
            rows_sha256=digest(canonical(rows)),
            originals=originals,
            artifact_bytes=lambda name: name.encode(),
        )

    return d, b, rows, read


def test_complete_readback_and_paired_estimands(manufactured_panel):
    d, b, rows, read = manufactured_panel
    panel = read()
    for name in ("primary", "factorial_interaction_v2", "adaptation_improved"):
        result = reader.contrast(
            d,
            panel,
            "ppo",
            name,
            "iid",
            analysis_rng=np.random.default_rng(0),
            draws=32,
        )
        assert result["conditional_interval"] == [1, 1] and result["block_sd"] == 0
    assert sum(
        cell["assigned"] for cell in reader.cell_readback(panel).values()
    ) == len(panel)
    assert (
        reader.hybrid_effect(
            d, panel, "ppo", "D", "v2", analysis_rng=np.random.default_rng(0), draws=16
        )["effect"]
        == 0
    )
    m = reader.metrics(list(reader.OUTCOMES))
    assert m["active_defense"] == 2 / 6 and m["confirmed_prevention"] == 4 / 6
    assert m["resolved_only_prevention"] == 4 / 5 and m["mean_sparse_return"] == 3 / 6
    assert reader.metrics(["truncated"])["resolved_only_prevention"] is None


@pytest.mark.parametrize(
    "fault",
    [
        "overlap",
        "missing",
        "duplicate",
        "hybrid",
        "source",
        "historical",
        "overrun",
        "stream",
    ],
)
def test_reject_invalid_census(manufactured_panel, fault):
    _, b, rows, read = manufactured_panel
    if fault == "overlap":
        b["excluded_ids"] = [0]
    if fault == "missing":
        rows.pop()
    if fault == "duplicate":
        rows.append(rows[0])
    if fault == "hybrid":
        next(r for r in rows if r["case"]["stage"] == "hybrid")["possession_prefix"] = (
            pin("mismatch")
        )
    if fault == "source":
        rows[0]["factory_sha256"] = pin("wrong")
    if fault == "historical":
        b["policies"]["historical.ppo.0@0"] = pin("wrong")
    if fault == "overrun":
        rows[0]["steps"] = 161
    if fault == "stream":
        b["streams"]["iid"]["episode_shot"] = b["streams"]["iid"]["policy_action"]
    with pytest.raises(ValueError):
        read()


def test_artifact_custody_and_fit_gate(tmp_path):
    p = tmp_path / "checkpoint"
    p.write_bytes(b"fixture")
    a = api.Artifact("checkpoint", pin("fixture"))
    assert a.verified_path(tmp_path) == p
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        a.verified_path(tmp_path)
    with pytest.raises(ValueError):
        api.Artifact("C:/elsewhere", pin("x"))
    with pytest.raises(ValueError):
        api.Fit("ppo", 0, "B", a, a, None, a)
    with pytest.raises(ValueError):
        api.Fit("sac", 0, "A", a, a, a, a)


def test_registered_training_order_repeats_latent_without_repeating_innovation():
    schedule = [(1, "fixed_actual"), (1, "pressure_actual"), (1, "fixed_actual")]
    kwargs = dict(shot_domain=pin("fixture-shot"), policy_domain=pin("fixture-policy"))
    first = list(api.training_assignments("v2", schedule, **kwargs))
    assert first == list(api.training_assignments("v2", schedule, **kwargs))
    assert len({r.key("episode_shot") for r in first}) == 3
    with pytest.raises(ValueError):
        list(api.training_assignments("v2", [(1, "fixed_risk")], **kwargs))


def test_prepared_hybrid_dispatch_records_registered_row(manufactured_panel):
    _, binding, _, _ = manufactured_panel
    case = api.Assessment("hybrid", "ppo.0.D", 102400, "v2", "iid", 0)
    commands = []

    class Frames:
        def reset(self, *, seed, options):
            assert seed == options["scenario_id"] == binding["panels"]["iid"][0]
            return np.zeros(14, np.float32), {}

        def step(self, action):
            commands.append(float(action[0]))
            obs = np.zeros(14, np.float32)
            obs[12] = 1
            end = len(commands) == 2
            return obs, int(end), end, False, {"private": "recorder only"}

    def witness(info, term, trunc):
        assert term and not trunc and info["private"] == "recorder only"
        return "on_target_save", pin("prefix"), True

    row = reader._record_assignment(
        case,
        binding,
        Frames(),
        lambda obs: np.ones(2, np.float32),
        rush=lambda obs: -np.ones(2, np.float32),
        terminal_witness=witness,
    )
    assert commands == [1, -1] and row["case"] == asdict(case)
    assert row["steps"] == 2 and row["observed_flight"] and row["sparse_return"] == 1
