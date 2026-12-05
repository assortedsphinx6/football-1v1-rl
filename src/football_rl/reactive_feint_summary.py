"""Pure Section 7 ledger validation and paired, fixed-keeper summaries."""

from collections import Counter
from collections.abc import Mapping
from itertools import product
from math import isfinite
from numbers import Integral, Real

import numpy as np


ARMS = ("A0", "A1", "A2", "A3", "A4")
KEEPERS = ("stationary", "random", "greedy", "rush", "angle-aware", "cautious")
OUTCOMES = ("goal", "save", "interception", "miss", "truncated")
REQUIRED_FIELDS = frozenset((
    "sid", "keeper", "arm", "outcome", "steps", "bait", "switch", "release",
    "opposite_duration_s", "opposite_displacement_m", "net_signed_displacement_m",
    "full_target", "interruption", "induction", "cautious_radial_cap_steps",
    "cautious_lateral_cap_steps", "possession_steps",
))
REALIZED_EPS = 1e-12
INDUCTION_LABELS = ("available", "no_bait", "a0_unavailable", "a1_unavailable", "both_unavailable")


def _int(value, label, lower, upper=None):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < lower
        or (upper is not None and value > upper)
    ):
        raise ValueError(f"{label} has invalid integer {value!r}")
    return int(value)


def _number(value, label, *, nonnegative=False):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not isfinite(value)
        or (nonnegative and value < 0)
    ):
        raise ValueError(f"{label} has invalid number {value!r}")
    return float(value)


def _milestone(row, name, steps):
    event = row[name]
    if event is None:
        return None
    if not isinstance(event, Mapping) or "step" not in event:
        raise ValueError(f"{name} must contain its pre-step index")
    return _int(event["step"], f"{name}.step", 0, steps - 1)


def _validate_rows(rows, ids):
    allowed = set(product(ids, KEEPERS, ARMS))
    index = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Every ledger row must be a mapping")
        if missing := REQUIRED_FIELDS.difference(row):
            raise ValueError(f"Missing ledger fields {sorted(missing)}")
        sid = _int(row["sid"], "scenario ID", 0)
        keeper, arm = row["keeper"], row["arm"]
        if not isinstance(keeper, str) or not isinstance(arm, str):
            raise ValueError("Keeper and arm must be strings")
        key = (sid, keeper, arm)
        if key not in allowed:
            raise ValueError(f"Unexpected ledger key {key}")
        if key in index:
            raise ValueError(f"Duplicate ledger key {key}")
        try:
            _validate_row(row)
        except ValueError as exc:
            raise ValueError(f"Invalid ledger row {key}: {exc}") from exc
        index[key] = row
    if len(index) != len(allowed):
        missing = sorted(allowed.difference(index))
        raise ValueError(f"Incomplete ledger: missing {len(missing)} assignments, first {missing[0]}")
    return index


def _validate_row(row):
    keeper, arm, outcome = (row[x] for x in ("keeper", "arm", "outcome"))
    if outcome not in OUTCOMES:
        raise ValueError(f"Unsupported or unresolved outcome {outcome!r}")
    steps = _int(row["steps"], "steps", 1, 160)
    possession = _int(row["possession_steps"], "possession_steps", 0, steps)
    for name in ("cautious_radial_cap_steps", "cautious_lateral_cap_steps"):
        _int(row[name], name, 0, possession if keeper == "cautious" else 0)
    events = {name: _milestone(row, name, steps) for name in (
        "bait", "switch", "release", "full_target",
    )}
    bait, switch, release, full = (events[x] for x in ("bait", "switch", "release", "full_target"))
    if bait is not None and arm not in ("A1", "A2", "A4"):
        raise ValueError("Bait on an unbaited arm")
    if switch is not None:
        if arm not in ("A2", "A3", "A4"):
            raise ValueError("Switch on a continuing arm")
        if arm in ("A2", "A4"):
            if bait is None:
                raise ValueError("Bait-conditioned switch missing bait onset")
            age = switch - bait
            if (arm == "A2" and age != 8) or (arm == "A4" and not 1 <= age < 12):
                raise ValueError(f"Invalid {arm} switch age {age}")
    if full is not None and (switch is None or full < switch):
        raise ValueError("Full opposite target without a preceding switch")
    if release is not None and any(
        event is not None and event >= release for event in (bait, switch, full)
    ):
        raise ValueError("Possession milestone at or after release")
    if (outcome in ("goal", "save") and release is None) or (
        outcome == "interception" and release is not None
    ):
        raise ValueError(f"Release/outcome phase mismatch for {outcome}")

    duration = _number(row["opposite_duration_s"], "opposite duration", nonnegative=True)
    displacement = _number(row["opposite_displacement_m"], "opposite displacement", nonnegative=True)
    net = row["net_signed_displacement_m"]
    if switch is None:
        if duration or displacement or net is not None:
            raise ValueError("Opposite movement recorded without a switch")
    else:
        _number(net, "net signed displacement")
    if not isinstance(row["interruption"], str) or not row["interruption"]:
        raise ValueError("Expected a nonempty interruption reason")
    if release is not None:
        _release_measurements(row["release"])
    if "first_opposite" in row:
        opposite = _milestone(row, "first_opposite", steps)
        if (opposite is not None) != (duration > REALIZED_EPS) or (
            opposite is not None
            and (switch is None or opposite < switch or (release is not None and opposite >= release))
        ):
            raise ValueError("Opposite milestone conflicts with switch, duration or release")
    if "fractional_opposite_segments" in row:
        _int(row["fractional_opposite_segments"], "fractional opposite segments", 0, steps)
    _validate_induction(row["induction"])


def _validate_induction(induction):
    if induction is None:
        return
    if not isinstance(induction, Mapping) or induction.get("availability") not in INDUCTION_LABELS:
        raise ValueError("Invalid induction availability")
    if induction["availability"] == "available":
        for name in ("signed_increment_difference_m_s", "signed_lateral_difference_m_s"):
            _number(induction.get(name), name)
        for name in (
            "onset_signed_lateral_difference_m_s", "signed_a0_increment_m_s", "signed_a1_increment_m_s",
        ):
            if name in induction:
                _number(induction[name], name)
    for arm in ("a0", "a1"):
        reason = induction.get(f"{arm}_status")
        if reason is not None and not isinstance(reason, str):
            raise ValueError(f"Invalid induction reason for {arm}")


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _distribution(values):
    if not len(values):
        return {"n": 0, "mean": None, "p10": None, "median": None, "p90": None}
    low, middle, high = np.percentile(values, (10, 50, 90))
    return {
        "n": len(values), "mean": float(np.mean(values)),
        "p10": float(low), "median": float(middle), "p90": float(high),
    }


def _ages(rows):
    return Counter(
        int(row["switch"]["step"] - row["bait"]["step"])
        for row in rows
        if row["switch"] is not None and row["bait"] is not None
    )


def _motion(rows):
    switches = [row for row in rows if row["switch"] is not None]
    realized = [row for row in switches if row["opposite_duration_s"] > REALIZED_EPS]
    full = sum(row["full_target"] is not None for row in switches)
    return {
        "bait_n": sum(row["bait"] is not None for row in rows),
        "switch_n": len(switches),
        "switch_by_bait_age": {str(age): count for age, count in sorted(_ages(rows).items())},
        "opposite_segment_n": len(realized),
        "opposite_segment_rate_given_switch": _rate(len(realized), len(switches)),
        "full_target_n": full,
        "fractional_opposite_segments": sum(int(row.get("fractional_opposite_segments", 0)) for row in switches),
        "full_target_rate_given_switch": _rate(full, len(switches)),
        "opposite_duration_s_given_switch": _distribution([row["opposite_duration_s"] for row in switches]),
        "opposite_displacement_m_given_switch": _distribution([row["opposite_displacement_m"] for row in switches]),
        "net_signed_displacement_m_given_switch": _distribution([row["net_signed_displacement_m"] for row in switches]),
        "interruption_counts": dict(sorted(Counter(row["interruption"] for row in rows).items())),
        "interruption_counts_given_switch": dict(sorted(Counter(row["interruption"] for row in switches).items())),
    }


def _cell(rows):
    counts = Counter(row["outcome"] for row in rows)
    goals, saves, interceptions, misses, truncations = (counts[outcome] for outcome in OUTCOMES)
    preventions = saves + interceptions + misses
    resolved = goals + preventions
    shot_outcomes = goals + saves + misses
    released = [row for row in rows if row["release"] is not None]
    possession = sum(int(row["possession_steps"]) for row in rows)
    radial = sum(int(row["cautious_radial_cap_steps"]) for row in rows)
    lateral = sum(int(row["cautious_lateral_cap_steps"]) for row in rows)
    pre_release_misses = sum(row["outcome"] == "miss" and row["release"] is None for row in rows)
    return {
        "assigned": len(rows), "resolved": resolved, "steps": sum(int(row["steps"]) for row in rows),
        "goals": goals, "saves": saves, "interceptions": interceptions, "misses": misses,
        "truncations": truncations, "pre_release_misses": pre_release_misses,
        "attacker_goal_rate": _rate(goals, len(rows)), "prevention": _rate(preventions, resolved),
        "conditional_shot_saves": _rate(saves, shot_outcomes) if not pre_release_misses else None,
        "resolved_shot_denominator": shot_outcomes - pre_release_misses,
        "mean_resolved_return": _rate(preventions - goals, resolved),
        "release_n": len(released),
        "release_after_bait_n": sum(row["bait"] is not None for row in released),
        "release_step": _distribution([row["release"]["step"] for row in released]),
        "release_geometry": _summarize_measurements([_release_measurements(row["release"]) for row in released]),
        "motion": _motion(rows),
        "cautious_caps": {
            "possession_steps": possession,
            "radial_steps": radial, "radial_step_rate": _rate(radial, possession),
            "radial_episode_n": sum(row["cautious_radial_cap_steps"] > 0 for row in rows),
            "lateral_steps": lateral, "lateral_step_rate": _rate(lateral, possession),
            "lateral_episode_n": sum(row["cautious_lateral_cap_steps"] > 0 for row in rows),
        },
    }


def _percentile_interval(values):
    if not len(values):
        return None
    return [float(bound) for bound in np.percentile(values, (2.5, 97.5), method="linear")]


def _goal_contrast(by_cell, terms, indices):
    count = indices.shape[1]
    observed = np.zeros(count, dtype=np.int8)
    lower_correction = upper_correction = 0
    term_summaries = []
    term_goals = []
    for keeper, arm, weight in terms:
        rows = by_cell[keeper, arm]
        goals = np.fromiter((row["outcome"] == "goal" for row in rows), dtype=np.int8, count=count)
        n_truncated = sum(row["outcome"] == "truncated" for row in rows)
        term_goals.append(goals)
        observed += weight * goals
        lower_correction += min(0, weight) * n_truncated
        upper_correction += max(0, weight) * n_truncated
        term_summaries.append({
            "keeper": keeper, "arm": arm, "weight": weight,
            "assigned": count, "goals": int(goals.sum()), "truncations": n_truncated,
            "goal_rate": float(goals.mean()),
        })
    boot = _percentile_interval(100.0 * observed[indices].mean(axis=1))
    outcome_total = int(observed.sum())
    result = {
        "assigned": count,
        "terms": term_summaries,
        "goal_difference_pp": 100.0 * outcome_total / count,
        "paired_bootstrap_95_pp": boot,
        "bootstrap_degenerate": boot[0] == boot[1],
        "truncation_bounds_pp": [
            100.0 * (outcome_total + lower_correction) / count,
            100.0 * (outcome_total + upper_correction) / count,
        ],
        "paired_differences": {
            "positive": int(np.count_nonzero(observed > 0)),
            "negative": int(np.count_nonzero(observed < 0)),
            "zero": int(np.count_nonzero(observed == 0)),
            "value_counts": {
                str(int(v)): int(n)
                for v, n in zip(*np.unique(observed, return_counts=True))
            },
        },
    }
    if len(terms) == 2 and [term[2] for term in terms] == [1, -1]:
        plus, minus = term_goals
        result["raw_goal_discordances"] = {
            "plus_only": int(np.count_nonzero(plus > minus)),
            "minus_only": int(np.count_nonzero(plus < minus)),
            "both_goal": int(np.count_nonzero(plus & minus)),
            "neither_recorded_goal": int(np.count_nonzero((plus | minus) == 0)),
        }
        left_rows, right_rows = (by_cell[keeper, arm] for keeper, arm, _ in terms)
        result["release_pairing"] = _release_pairing(left_rows, right_rows)
    return result


def _release_measurements(event):
    points = {}
    for field in ("time_s", "depth_m"):
        if field in event:
            points[field] = _number(event[field], f"release.{field}", nonnegative=True)
    if "ball_m" in event:
        xy = event["ball_m"]
        if not isinstance(xy, (list, tuple, np.ndarray)) or len(xy) != 2:
            raise ValueError("Release ball position requires x and y")
        points["lateral_m"] = _number(xy[1], "release.ball_m[1]")
    return points


def _summarize_measurements(points):
    return {
        field: _distribution([event[field] for event in points if field in event])
        for field in ("time_s", "depth_m", "lateral_m")
    }


def _release_pairing(plus_rows, minus_rows):
    plus = [row["release"] for row in plus_rows]
    minus = [row["release"] for row in minus_rows]
    both = [(x, y) for x, y in zip(plus, minus) if x is not None and y is not None]
    differences = []
    for x, y in both:
        x_measurements, y_measurements = _release_measurements(x), _release_measurements(y)
        differences.append({
            field: x_measurements[field] - y_measurements[field]
            for field in x_measurements.keys() & y_measurements.keys()
        })
    return {
        "both": len(both),
        "plus_only": sum(x is not None and y is None for x, y in zip(plus, minus)),
        "minus_only": sum(x is None and y is not None for x, y in zip(plus, minus)),
        "neither": sum(x is None and y is None for x, y in zip(plus, minus)),
        "plus_pre_release_interception_n": sum(row["outcome"] == "interception" for row in plus_rows),
        "minus_pre_release_interception_n": sum(row["outcome"] == "interception" for row in minus_rows),
        "step_difference_given_both": _distribution([x["step"] - y["step"] for x, y in both]),
        "geometry_differences_given_both": _summarize_measurements(differences),
    }


def _induction(rows, indices):
    assigned = [row["induction"] for row in rows]
    available = np.array([x is not None and x["availability"] == "available" for x in assigned])
    boot_counts = available[indices].sum(axis=1)
    usable = boot_counts > 0
    result = {
        "assigned": len(assigned), "both_available": int(available.sum()),
        "availability_counts": dict(sorted(Counter(
            x["availability"] if x is not None else "not_recorded" for x in assigned
        ).items())),
        "a0_status_counts": dict(sorted(Counter(
            (x.get("a0_status") or "not_recorded") if x is not None else "not_recorded" for x in assigned
        ).items())),
        "a1_status_counts": dict(sorted(Counter(
            (x.get("a1_status") or "not_recorded") if x is not None else "not_recorded" for x in assigned
        ).items())),
        "conditional_on_both_arms_ongoing_in_possession": True,
    }
    for name in ("signed_increment_difference_m_s", "signed_lateral_difference_m_s"):
        # Zero fills are used only for sums. Their availability counts stay zero.
        values = np.array([x[name] if has_value else 0 for x, has_value in zip(assigned, available)], dtype=float)
        info = _distribution(values[available])
        info["paired_bootstrap_95_m_s"] = _percentile_interval(
            values[indices[usable]].sum(axis=1) / boot_counts[usable]
        )
        info["bootstrap_valid_replicates"] = int(usable.sum())
        result[name] = info
    for name in (
        "onset_signed_lateral_difference_m_s", "signed_a0_increment_m_s", "signed_a1_increment_m_s",
    ):
        result[name] = _distribution([
            x[name] for x, has_value in zip(assigned, available) if has_value and name in x
        ])
    return result


def _activation(by_cell, cells, n_scenarios):
    pursuit = ("greedy", "rush", "cautious")
    a4 = {keeper: cells[keeper]["A4"]["motion"] for keeper in pursuit}
    baits = {keeper: motion["bait_n"] for keeper, motion in a4.items()}
    switches = {keeper: motion["switch_n"] for keeper, motion in a4.items()}
    crosses = {keeper: motion["opposite_segment_n"] for keeper, motion in a4.items()}
    pooled_switches = sum(switches.values())
    pooled_crosses = sum(crosses.values())
    ages = sorted({age for keeper in pursuit for age in _ages(by_cell[keeper, "A4"])})
    a1_rush_releases = cells["rush"]["A1"]["release_after_bait_n"]
    room_for_review = sum(
        cell["misses"] + cell["truncations"]
        for keeper_cells in cells.values()
        for cell in keeper_cells.values()
    )
    criteria = {
        "registered_200_scenario_population_size": n_scenarios == 200,
        "a4_bait_at_least_40_in_each_pursuit_keeper": all(n >= 40 for n in baits.values()),
        "a4_at_least_20_switches_against_one_pursuit_keeper": max(switches.values()) >= 20,
        "a4_opposite_segment_in_at_least_half_pooled_switches": bool(
            pooled_switches and 2 * pooled_crosses >= pooled_switches
        ),
        "a1_at_least_one_rush_release_after_bait": a1_rush_releases >= 1,
        "at_least_two_a4_switch_ages_across_pursuit_keepers": len(ages) >= 2,
        "different_a4_switch_counts_across_pursuit_keepers": len(set(switches.values())) >= 2,
        "no_misses_or_timeouts_requiring_review": room_for_review == 0,
    }
    return {
        "criteria": criteria, "passed_registered_checks": all(criteria.values()),
        "pursuit_keepers": list(pursuit),
        "a4_bait_counts": baits, "a4_switch_counts": switches, "a4_opposite_counts": crosses,
        "a4_pooled_switch_n": pooled_switches, "a4_pooled_opposite_n": pooled_crosses,
        "a4_pooled_opposite_rate_given_switch": _rate(pooled_crosses, pooled_switches),
        "a4_ages_across_pursuit_keepers": ages,
        "a1_rush_release_after_bait_n": a1_rush_releases,
        "rush": {
            "assigned": n_scenarios, "a4_bait_n": baits["rush"], "a4_switch_n": switches["rush"],
            "a4_opposite_segment_n": crosses["rush"],
            "a4_opposite_rate_given_switch": _rate(crosses["rush"], switches["rush"]),
        },
        "misses_or_timeouts_requiring_review": room_for_review,
    }


def summarize(rows, scenario_ids, arms, keepers, *, bootstrap_seed=0x52464253, resamples=10000):
    """Summarize one complete assigned stage with shared paired ID resampling.

    Goal incidence is on all assigned scenarios. A recorded truncation is retained
    and contributes to bounds on the unknown outcome, separately from the
    bootstrap for the recorded-goal count. There is no simulator dependency.
    """
    if sorted(arms) != sorted(ARMS) or sorted(keepers) != sorted(KEEPERS):
        raise ValueError("Expected all five registered attacker arms and six registered keepers")
    ids = sorted(_int(sid, "assigned scenario ID", 0) for sid in scenario_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Assigned scenario IDs must be nonempty and unique")
    count = len(ids)
    seed = _int(bootstrap_seed, "bootstrap seed", 0)
    repetitions = _int(resamples, "bootstrap repetitions", 1)
    index = _validate_rows(rows, ids)
    by_cell = {(keeper, arm): [index[sid, keeper, arm] for sid in ids] for keeper, arm in product(KEEPERS, ARMS)}
    cells = {keeper: {arm: _cell(by_cell[keeper, arm]) for arm in ARMS} for keeper in KEEPERS}
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    indices = rng.integers(count, size=(repetitions, count))
    pairs = (("A4", "A2"), ("A4", "A3"), ("A4", "A1"), ("A1", "A0"))
    paired_goal_contrasts = {
        keeper: {
            f"{a}_minus_{b}": _goal_contrast(by_cell, ((keeper, a, 1), (keeper, b, -1)), indices)
            for a, b in pairs
        }
        for keeper in KEEPERS
    }
    primary = dict(paired_goal_contrasts["rush"]["A4_minus_A2"], materiality_reference_pp=5.0)
    interaction = _goal_contrast(by_cell, (
        ("rush", "A4", 1), ("rush", "A2", -1),
        ("cautious", "A4", -1), ("cautious", "A2", 1),
    ), indices)
    return {
        "n_scenarios": count,
        "n_encounters": len(index),
        "steps": sum(cell["steps"] for keeper_cells in cells.values() for cell in keeper_cells.values()),
        "bootstrap": {
            "seed": seed, "resamples": repetitions, "rng": "PCG64",
            "unit": "scenario ID", "id_order": "ascending",
            "shared_indices_across_keepers_and_arms": True, "fixed_policy_conditioning": True,
            "multiplicity_adjusted": False,
        },
        "cells": cells, "primary": primary, "secondary": paired_goal_contrasts,
        "rush_minus_cautious": interaction,
        "induction": {keeper: _induction(by_cell[keeper, "A1"], indices) for keeper in KEEPERS},
        "activation": _activation(by_cell, cells, count),
    }
