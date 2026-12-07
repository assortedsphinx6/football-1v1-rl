"""Read saved, independently sealed comparative panels. No simulator or training entry."""

from collections import Counter
from itertools import product
import json
import math
import re

import numpy as np

from .evidence import blob
from .protocol import canonical, digest, fields, integer

OUTCOMES = (
    "goal",
    "interception",
    "on_target_save",
    "off_target_contact",
    "natural_miss",
    "truncated",
)
ACTIVE = {"interception", "on_target_save"}
PREVENTED = ACTIVE | {"off_target_contact", "natural_miss"}
BANKS = ("iid", "held_out")
COSTS = (
    "train_steps",
    "collection_steps",
    "actor_updates",
    "critic_updates",
    "value_updates",
    "temperature_updates",
    "supervised_updates",
    "supervised_rows",
    "offline_rows",
    "replay_rows",
    "wall_s",
    "cpu_s",
)


def sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected SHA-256")
    return value


def original_checkpoints(repository):
    """Read the twelve original actor digests from the immutable M3/M4 records."""
    pin = "27527610ce9f31cf62d5ba95ccd2f526e74a1114"
    files = json.loads(blob(repository, pin, "results/m4_fits/set.json"))["runs"]
    actors = {}
    for seed in range(3):
        for algorithm in ("ppo", "sac"):
            path = f"results/m3_official/{algorithm}-s{seed}/run.json"
            actors[algorithm, seed] = json.loads(blob(repository, pin, path))[
                "checkpoint_sha256"
            ]
        for algorithm in ("bc", "iql"):
            actors[algorithm, seed] = files[f"{algorithm}-s{seed}"]["checkpoint.pt"][
                "sha256"
            ]
    return actors


def read_panel(plan, plan_sha256, rows, actor_bytes, originals):
    """Authenticate a planned cell matrix and reject partial/duplicated/unpaired panels.

    actor_bytes(name) supplies local checkpoint bytes. Plan digest must be independent.
    Scores always use all assigned starts. Output indexes preserve physical scenario IDs.
    """
    if (
        plan["schema"] != "football-final-benchmark/v1"
        or digest(canonical(plan)) != plan_sha256
    ):
        raise ValueError("Unsealed benchmark plan")
    if digest(canonical(rows)) != sha(plan["rows_sha256"]):
        raise ValueError("Assessment ledger digest mismatch")
    fields(plan["populations"], ("train", "diagnostic", *BANKS))
    used = set()
    for ids in plan["populations"].values():
        if (
            not isinstance(ids, list)
            or not ids
            or len(set(ids)) != len(ids)
            or used.intersection(ids)
        ):
            raise ValueError("Empty, overlapping or duplicate population")
        for sid in ids:
            integer(sid)
        used.update(ids)
    fields(plan["environments"], ("v1", "v2"))
    fields(plan["recipes"], ("original", "improved"))
    for registration in [
        *plan["environments"].values(),
        *plan["recipes"].values(),
        plan["conditions"],
    ]:
        sha(registration)
    if (
        len(set(plan["environments"].values())) != 2
        or len(set(plan["recipes"].values())) != 2
    ):
        raise ValueError("Environment and recipe versions require distinct seals")
    actors = plan["actors"]
    if not actors:
        raise ValueError("Missing benchmark actors")
    budgets, control_pairs, cells, expected = {}, {}, {}, set()
    for seal, contract in plan["controls"].items():
        fields(
            contract,
            (
                "initialization",
                "physical_pairing",
                "policy_noise",
                "update_budget",
                "data_split",
                "endpoint_rule",
                "assessment_rule",
            ),
        )
        if (
            any(not isinstance(v, str) or not v.strip() for v in contract.values())
            or digest(canonical(contract)) != seal
        ):
            raise ValueError("Incomplete or altered matched-control contract")
    for name, actor in actors.items():
        if digest(actor_bytes(name)) != sha(actor["checkpoint"]):
            raise ValueError("Checkpoint differs from registration")
        env, recipe, role = actor["train_env"], actor["recipe"], actor["role"]
        algo, seed = actor["algorithm"], actor["seed"]
        integer(seed)
        if (
            env not in plan["environments"]
            or recipe not in plan["recipes"]
            or role not in ("historical", "fresh")
            or algo not in ("ppo", "sac", "bc", "iql")
            or (role == "historical" and (env, recipe) != ("v1", "original"))
        ):
            raise ValueError("Unknown actor or historical training identity")
        if role == "historical" and actor["checkpoint"] != originals.get((algo, seed)):
            raise ValueError("Historical checkpoint differs from frozen evidence")
        # Each registered endpoint represents an efficiency checkpoint or final actor.
        key = (algo, seed, actor["endpoint"], role, env, recipe)
        if key in cells:
            raise ValueError("Duplicate actor cell")
        cells[key] = name
        controls = sha(actor["matched_controls"])
        if role == "fresh":
            if controls not in plan["controls"]:
                raise ValueError("Missing matched-control contract")
            pair = (algo, seed, actor["endpoint"])
            if control_pairs.setdefault(pair, controls) != controls:
                raise ValueError("Unmatched fresh control specification")
        fields(actor["cost"], COSTS)
        for k, value in actor["cost"].items():
            if value is None and role == "historical":
                continue
            if k.endswith("_s"):
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("Invalid runtime")
            else:
                integer(value)
        budgets[name] = dict(actor["cost"], assessment_resets=0, assessment_steps=0)
        tests = actor["evaluation"]
        fields(tests, plan["environments"])
        if tests[env] != "compatible":
            raise ValueError("Actor incompatible with its own training environment")
        for version, reason in tests.items():
            if reason != "compatible":
                if (
                    not isinstance(reason, str)
                    or not reason.startswith("incompatible: ")
                    or len(reason) <= 14
                ):
                    raise ValueError("Missing compatibility decision")
                continue
            expected.update(
                (name, version, bank, sid)
                for bank in BANKS
                for sid in plan["populations"][bank]
            )
    if {key[0] for key in control_pairs} != {"ppo", "sac", "bc", "iql"}:
        raise ValueError("Missing fresh algorithm family")
    if {(k[0], k[1]) for k in cells if k[3] == "historical"} != set(originals):
        raise ValueError("Missing original actors")
    for algo, seed, endpoint in control_pairs:
        for env, recipe in product(plan["environments"], plan["recipes"]):
            if (algo, seed, endpoint, "fresh", env, recipe) not in cells:
                raise ValueError("Missing fresh environment-by-recipe control")
    result = {}
    for row in rows:
        integer(row["scenario_id"])
        key = (row["actor"], row["eval_env"], row["bank"], row["scenario_id"])
        if key not in expected or key in result or row["outcome"] not in OUTCOMES:
            raise ValueError("Unexpected, duplicate or invalid terminal row")
        if row["conditions"] != plan["conditions"]:
            raise ValueError("Mismatched comparison conditions")
        integer(row["steps"], 1)
        budgets[row["actor"]]["assessment_steps"] += row["steps"]
        budgets[row["actor"]]["assessment_resets"] += 1
        result[key] = row["outcome"]
    if set(result) != expected:
        raise ValueError("Incomplete assessment")
    return result, budgets


def rates(outcomes):
    n = len(outcomes)
    if not n:
        raise ValueError("Empty assessment")
    counts = Counter(outcomes)
    if set(counts) - set(OUTCOMES):
        raise ValueError("Unknown terminal classification")
    return dict(
        assigned=n,
        **{k: counts[k] for k in OUTCOMES},
        active_defense=sum(counts[k] for k in ACTIVE) / n,
        prevention=sum(counts[k] for k in PREVENTED) / n,
    )


def paired_effect(
    panel,
    pairs,
    scenario_ids,
    bank,
    seed,
    resamples=2000,
    *,
    actors,
    event=ACTIVE,
    strata=None,
):
    """pairs contains (left actor,eval env),(right actor,eval env) per matched seed.
    Each bootstrap draw shares physical IDs across all fixed checkpoints. Units: fractions.
    """
    integer(resamples, 2)
    if not pairs or not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Need matched actor pairs and unique physical IDs")
    if len(set(left for left, _ in pairs)) != len(pairs) or len(
        set(right for _, right in pairs)
    ) != len(pairs):
        raise ValueError("Duplicate seed pairs")
    training_pairs = [
        (actors[left[0]]["seed"], actors[right[0]]["seed"]) for left, right in pairs
    ]
    if any(left != right for left, right in training_pairs) or len(
        set(training_pairs)
    ) != len(pairs):
        raise ValueError("Independent registered training-seed pairs required")
    if not event or not set(event) <= set(OUTCOMES):
        raise ValueError("Unknown outcome contrast")
    groups = {}
    if strata is not None and set(strata) != set(scenario_ids):
        raise ValueError("Incomplete registered strata")
    for index, sid in enumerate(scenario_ids):
        groups.setdefault(strata[sid] if strata is not None else None, []).append(index)
    effects = np.array(
        [
            [
                int(panel[(*right, bank, sid)] in event)
                - int(panel[(*left, bank, sid)] in event)
                for sid in scenario_ids
            ]
            for left, right in pairs
        ]
    )
    return paired_summary(
        effects, groups.values(), np.random.default_rng(seed), resamples
    )


def paired_summary(effects, strata_indices, rng, resamples):
    """Conditional intervals and between-fit spread for an aligned block-by-start matrix."""
    per_seed = effects.mean(axis=1)
    per_id = effects.mean(axis=0)
    panels = [per_id[indices] for indices in strata_indices]
    boot = [
        sum(rng.choice(v, size=len(v), replace=True).sum() for v in panels)
        / len(per_id)
        for _ in range(resamples)
    ]
    return dict(
        effect=float(per_seed.mean()),
        per_seed=per_seed.tolist(),
        training_seed_sd=float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
        conditional_scenario_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )
