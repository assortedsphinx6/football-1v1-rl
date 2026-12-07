"""F1A assessment adapter and readback. Accepts sealed plans and saved terminal rows."""

from collections import defaultdict
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from .benchmark import ACTIVE, OUTCOMES, PREVENTED, paired_summary, rates, sha
from .final_contract import Assessment, Episode, assessment_slots, endpoints
from .protocol import canonical, digest, fields, integer


def metrics(outcomes):
    r = rates(outcomes)
    resolved = r["assigned"] - r["truncated"]
    confirmed = sum(r[k] for k in PREVENTED)
    return dict(
        r,
        resolved=resolved,
        confirmed_prevention=r["prevention"],
        resolved_only_prevention=confirmed / resolved if resolved else None,
        mean_sparse_return=(confirmed - r["goal"]) / r["assigned"],
    )


def assignment(case, binding):
    """Resolve an ordinal on an externally registered bank; hybrid aliases endpoint IID."""
    sid = binding["panels"][case.bank][case.slot]
    if case.bank == "held_out":
        opponent = {"v1": "adaptive", "v2": "fixed_risk"}[case.version]
    else:
        opponent = {
            "v1": ("direct", "dribbling"),
            "v2": ("fixed_actual", "pressure_actual"),
        }[case.version][case.slot % 2]
    domains = binding["streams"][case.bank]
    return Episode(
        case.version,
        opponent,
        sid,
        0,
        domains["episode_shot"],
        domains["policy_action"],
    )


def _public_episode(env, policy, *, reset_seed, physical_id, horizon=160):
    """Inner loop for a counted assignment. F1A tests inject manufactured frames only."""
    obs, _ = env.reset(seed=reset_seed, options={"scenario_id": physical_id})
    total = 0.0
    for step in range(1, horizon + 1):
        public = np.array(obs, dtype=np.float32, copy=True)
        if public.shape != (14,) or not np.isfinite(public).all():
            raise ValueError("Invalid public observation")
        command = np.asarray(policy(public))
        if (
            command.dtype != np.float32
            or command.shape != (2,)
            or not np.isfinite(command).all()
            or (np.abs(command) > 1).any()
        ):
            raise ValueError("Invalid submitted command")
        obs, reward, term, trunc, info = env.step(command)
        total += reward
        if term and trunc:
            raise ValueError("Ambiguous terminal flags")
        if term or trunc:
            return step, total, term, trunc, info
    raise ValueError("Missing native endpoint at horizon")


def _record_assignment(
    case, binding, counted_env, policy, *, rush, terminal_witness, retain=None
):
    """Prepared inner dispatch; constructed by a future authorized supervisor.

    terminal_witness(info, terminated, truncated) returns (outcome, prefix_sha256,
    observed_flight) from the recorder. Policies only receive public observations.
    """
    episode = assignment(case, binding)
    if case.stage == "hybrid":

        from .final_controllers import hybrid

        controller = hybrid(policy, rush)

    else:
        controller = policy
    steps, score, term, trunc, info = _public_episode(
        counted_env,
        controller,
        reset_seed=episode.physical_id,
        physical_id=episode.physical_id,
    )
    outcome, prefix, flight = terminal_witness(info, term, trunc)
    if retain is not None:
        retain(case, info)
    return dict(
        case=asdict(case),
        assignment_sha256=digest(canonical(asdict(episode))),
        actor_sha256=binding["policies"][f"{case.actor}@{case.checkpoint}"],
        factory_sha256=binding["environments"][case.version],
        steps=steps,
        outcome=outcome,
        sparse_return=float(score),
        terminated=bool(term),
        truncated=bool(trunc),
        possession_prefix=sha(prefix),
        observed_flight=flight,
    )


def _validate_binding(design, binding, originals, artifact_bytes):
    fields(
        binding,
        (
            "schema",
            "design",
            "panels",
            "excluded_ids",
            "streams",
            "environments",
            "policies",
            "registration",
            "control_seals",
        ),
    )
    if binding["schema"] != "football-final-binding/v1" or binding["design"] != digest(
        canonical(design)
    ):
        raise ValueError("Different benchmark design")
    sha(binding["registration"])
    fields(binding["environments"], ("v1", "v2"))
    if len({sha(x) for x in binding["environments"].values()}) != 2:
        raise ValueError("Distinct factory seals required")
    banks = ("iid", "held_out", "diagnostic")
    fields(binding["panels"], banks)
    fields(binding["streams"], banks)
    excluded = binding["excluded_ids"]
    used = set(excluded)
    for sid in excluded:
        integer(sid)
    domains = set()
    for bank in banks:
        ids = binding["panels"][bank]
        if (
            len(ids) != design["panel_sizes"][bank]
            or len(set(ids)) != len(ids)
            or used.intersection(ids)
        ):
            raise ValueError("Incorrect or overlapping panel")
        for sid in ids:
            integer(sid)
        used.update(ids)
        streams = binding["streams"][bank]
        fields(streams, ("episode_shot", "policy_action"))
        for value in streams.values():
            if sha(value) in domains:
                raise ValueError("Reused RNG domain")
            domains.add(value)
    # Hash actual model/controller bytes once. The R6 registration independently
    # authenticates source, training provenance, RNG bindings and exclusions.
    policies = binding["policies"]
    expected = {}
    for actor, dose, _ in endpoints(design):
        checkpoints = (
            design["online_diagnostics"]
            if actor.split(".")[0] in ("sac", "ppo")
            else [dose]
        )
        for step in checkpoints:
            key = f"{actor}@{step}"
            expected[key] = actor
    fields(policies, expected)
    for key, actor in expected.items():
        h = sha(policies[key])
        if digest(artifact_bytes(key)) != h:
            raise ValueError("Actor bytes differ from binding")
        if actor.startswith("historical."):
            _, algo, seed = actor.split(".")
            if originals[algo, int(seed)] != h:
                raise ValueError("Historical identity mismatch")
    fields(
        binding["control_seals"],
        (f"{a}.{i}" for a, n in design["blocks"].items() for i in range(n)),
    )
    for seal in binding["control_seals"].values():
        sha(seal)


def read_assessment(
    design, binding, *, binding_sha256, rows, rows_sha256, originals, artifact_bytes
):
    """Read all assigned stages once. Digests supplied independently of the objects."""
    if digest(canonical(binding)) != sha(binding_sha256) or digest(
        canonical(rows)
    ) != sha(rows_sha256):
        raise ValueError("Unverified assessment inputs")
    _validate_binding(design, binding, originals, artifact_bytes)
    expected = set(assessment_slots(design))
    panel = {}
    for row in rows:
        case = Assessment(**row["case"])
        integer(case.slot)
        integer(case.checkpoint)
        if case not in expected:
            raise ValueError("Duplicate or unexpected assignment")
        expected.remove(case)
        episode = assignment(case, binding)
        outcome = row["outcome"]
        steps = row["steps"]
        integer(steps, 1)
        if (
            steps > design["max_steps_per_episode"]
            or outcome not in OUTCOMES
            or type(row["terminated"]) is not bool
            or type(row["truncated"]) is not bool
            or row["terminated"] != (outcome != "truncated")
            or row["truncated"] != (outcome == "truncated")
            or (row["truncated"] and steps != design["max_steps_per_episode"])
            or type(row["sparse_return"]) not in (float, int)
            or row["sparse_return"]
            != (-1 if outcome == "goal" else 0 if outcome == "truncated" else 1)
            or row["actor_sha256"]
            != binding["policies"][f"{case.actor}@{case.checkpoint}"]
            or row["factory_sha256"] != binding["environments"][case.version]
            or row["assignment_sha256"] != digest(canonical(asdict(episode)))
        ):
            raise ValueError("Invalid outcome, exposure or provenance")
        if type(row["observed_flight"]) is not bool:
            raise ValueError("Expected observed flight flag")
        sha(row["possession_prefix"])
        panel[case] = row
    if expected:
        raise ValueError("Missing assigned terminal rows")
    for case, row in panel.items():
        if case.stage == "hybrid":
            ll = Assessment(
                "endpoint", case.actor, case.checkpoint, case.version, "iid", case.slot
            )
            reference = panel[ll]
            if row["observed_flight"] != reference["observed_flight"] or (
                not row["observed_flight"]
                and any(
                    row[k] != reference[k]
                    for k in ("outcome", "steps", "sparse_return")
                )
            ):
                raise ValueError("Hybrid diverged before a flight decision")
            if row["possession_prefix"] != reference["possession_prefix"]:
                raise ValueError("Hybrid possession prefix differs from LL")
    return panel


# (coefficient, training condition, deployment). The endpoint bank is selected separately.
CONTRASTS = {
    "primary": [(1, "D", "v2"), (-1, "C", "v2")],
    "recipe_v1": [(1, "B", "v1"), (-1, "A", "v1")],
    "forward_transfer_original": [(1, "A", "v2"), (-1, "A", "v1")],
    "forward_transfer_improved": [(1, "B", "v2"), (-1, "B", "v1")],
    "adaptation_original": [(1, "C", "v2"), (-1, "A", "v2")],
    "adaptation_improved": [(1, "D", "v2"), (-1, "B", "v2")],
    "backward_retention_original": [(1, "C", "v1"), (-1, "A", "v1")],
    "backward_retention_improved": [(1, "D", "v1"), (-1, "B", "v1")],
}
for _env in ("v1", "v2"):
    for _original, _improved in (("A", "B"), ("C", "D")):
        CONTRASTS[f"{_improved}-{_original}_on_{_env}"] = [
            (1, _improved, _env),
            (-1, _original, _env),
        ]
    CONTRASTS["D-A_on_" + _env] = [(1, "D", _env), (-1, "A", _env)]
    CONTRASTS["factorial_interaction_" + _env] = [
        (1, "D", _env),
        (-1, "C", _env),
        (-1, "B", _env),
        (1, "A", _env),
    ]


def contrast(design, panel, algorithm, name, bank, *, analysis_rng, draws=10000):
    """Difference in active-defense fractions; bootstrap common slots within opponent."""
    if bank not in ("iid", "held_out"):
        raise ValueError("Expected endpoint bank")
    integer(draws, 2)
    dose = (
        design["online_transitions_per_fit"]
        if algorithm in ("ppo", "sac")
        else design["offline_batches"]
    )
    size = design["panel_sizes"][bank]
    values = np.zeros((design["blocks"][algorithm], size))
    for block, slot in product(range(len(values)), range(size)):
        for sign, arm, env in CONTRASTS[name]:
            key = Assessment(
                "endpoint", f"{algorithm}.{block}.{arm}", dose, env, bank, slot
            )
            values[block, slot] += sign * (panel[key]["outcome"] in ACTIVE)
    slots = np.arange(size)
    strata = [slots] if bank == "held_out" else [slots[::2], slots[1::2]]
    result = paired_summary(values, strata, analysis_rng, draws)
    return dict(
        effect=result["effect"],
        per_block=result["per_seed"],
        block_sd=result["training_seed_sd"],
        conditional_interval=result["conditional_scenario_interval"],
    )


def cell_readback(panel):
    """Completed encounters and actual transitions by actor, stage, bank and opponent stratum."""
    groups = defaultdict(list)
    for case, row in panel.items():
        stratum = None if case.bank == "held_out" else case.slot % 2
        key = (
            case.stage,
            case.actor,
            case.checkpoint,
            case.version,
            case.bank,
            stratum,
        )
        groups[key].append(row)
    return {
        k: dict(
            metrics([r["outcome"] for r in rows]), steps=sum(r["steps"] for r in rows)
        )
        for k, rows in groups.items()
    }


def hybrid_effect(
    design, panel, algorithm, condition, version, *, analysis_rng, draws=10000
):
    """LA minus LL in active defense for paired online actors and the fixed IID subset."""
    integer(draws, 2)
    if algorithm not in ("ppo", "sac"):
        raise ValueError("Hybrid assessment uses fresh online endpoints")
    size = design["panel_sizes"]["hybrid_iid_subset"]
    effects = np.zeros((design["blocks"][algorithm], size))
    for block, slot in product(range(len(effects)), range(size)):
        case = Assessment(
            "hybrid",
            f"{algorithm}.{block}.{condition}",
            design["online_transitions_per_fit"],
            version,
            "iid",
            slot,
        )
        ll = replace(case, stage="endpoint")
        effects[block, slot] = int(panel[case]["outcome"] in ACTIVE) - int(
            panel[ll]["outcome"] in ACTIVE
        )
    slots = np.arange(size)
    return paired_summary(effects, [slots[::2], slots[1::2]], analysis_rng, draws)
