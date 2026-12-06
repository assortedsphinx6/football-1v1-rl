"""Independent ledger readback for the same-state frozen SAC critic experiment."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


COMMANDS = ("actor", "greedy", "rush", "hold")
PHASES = ("possession", "flight")
STRATA = tuple((phase, opp) for phase in PHASES for opp in ("direct", "dribbling"))
TERMINAL = {"goal": -1, "interception": 1, "save": 1, "miss": 1}
ATOL = 1e-10
PROJECTED_ATOL = 1e-7
N_BOOT = 20_000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(
        obj, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def file_sha(path):
    with path.open("rb") as stream:
        import hashlib

        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_token(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def finite_pair(value):
    x = np.asarray(value, dtype=float)
    check(x.shape == (2,) and np.isfinite(x).all(), "invalid vector or Q twins")
    return x


def prefix_census(folder, cfg):
    lo, hi = cfg["physical_ids"]["prefix"]
    check(hi - lo == 128, "prefix allocation")
    selected = Counter()
    attempts = list(rows(folder / "prefix_attempts.jsonl"))
    prefixes = list(rows(folder / "prefixes.jsonl"))
    take = iter(prefixes)
    grouped = {}
    ids = []
    for offset in range(hi - lo):
        phase, opponent = key = STRATA[offset % 4]
        if selected[key] == 16:
            continue
        sid = lo + offset
        ids.append(sid)
        check(len(ids) <= len(attempts), "missing prefix attempt")
        attempt = attempts[len(ids) - 1]
        check(
            attempt["sid"] == sid and type(attempt["eligible"]) is bool,
            "prefix attempt/order",
        )
        steps = attempt["steps"]
        check(type(steps) is int and 1 <= steps <= 160, "prefix transition census")
        if not attempt["eligible"]:
            check(
                attempt["reason"] in {*TERMINAL, "early-release", "truncated"},
                "ineligible prefix reason",
            )
            continue
        check(attempt["reason"] == "selected", "selected attempt reason")
        p = next(take, None)
        ordinal = selected[key]
        check(
            p is not None and p["sid"] == sid and (p["phase"], p["opponent"]) == key,
            "selected prefix order",
        )
        check(
            p["ordinal"] == ordinal and p["sac_subset"] is (ordinal < 12),
            "prefix selection",
        )
        check(
            p["reset_options"] == {"scenario_id": sid}
            and p["reset_seed"] == cfg["rng_domains"]["prefix_sim"][0] + offset,
            "prefix reset",
        )
        check(
            sha256(
                canonical({k: v for k, v in p.items() if k != "record_sha256"})
            ).hexdigest()
            == p["record_sha256"],
            "prefix record digest",
        )
        state = p["state"]
        check(
            sha256(canonical(state)).hexdigest() == p["state_sha256"],
            "prefix state digest",
        )
        check(
            len(p["commands"]) == steps == state["state"]["steps"],
            "prefix command horizon",
        )
        check(
            state["scenario_id"] == sid
            and state["opponent"] == opponent
            and hash_token(state["prefix_sha256"]),
            "prefix witness identity",
        )
        check(
            bool(state["state"]["shot"]) == (phase == "flight")
            and state["state"]["outcome"] == "ongoing",
            "prefix boundary",
        )
        if phase == "possession":
            check(steps == 1 + 4 * ((offset // 4) % 4), "possession boundary step")
        for cmd in p["commands"]:
            check(np.max(np.abs(finite_pair(cmd))) <= 1, "prefix command range")
        if ordinal < 12:
            grouped[sid] = p
        selected[key] += 1
    check(
        len(ids) == len(attempts)
        and list(take) == []
        and len(prefixes) == 64
        and len(grouped) == 48,
        "prefix count",
    )
    check(all(selected[key] == 16 for key in STRATA), "prefix strata quota")
    return attempts, grouped


def suffix_census(folder, cfg, states):
    groups = defaultdict(dict)
    expected_noise = {}
    fixed = {}
    temps = {}
    for r in rows(folder / "suffixes.jsonl"):
        sid, seed, cmd, rep = r["sid"], r["seed"], r["command"], r["rep"]
        check(
            sid in states
            and seed in cfg["actors"]
            and cmd in COMMANDS
            and type(rep) is int
            and 0 <= rep < 4,
            "suffix identity",
        )
        p = states[sid]
        check(
            (r["phase"], r["opponent"], r["state_sha256"])
            == (p["phase"], p["opponent"], p["state_sha256"]),
            "restored state",
        )
        check(
            type(r["steps"]) is int and 1 <= r["steps"] <= 160 - len(p["commands"]),
            "suffix horizon",
        )
        if (sid, rep) not in expected_noise:
            z = (
                np.random.default_rng(
                    [cfg["rng_domains"]["continuation"][0] + rep, sid]
                )
                .standard_normal((160, 2))
                .astype("<f4")
            )
            expected_noise[sid, rep] = sha256(z.tobytes()).hexdigest()
        check(
            r["noise_sha256"] == expected_noise[sid, rep],
            "continuation digest/coupling",
        )
        submitted, normalized, projected, q = [
            finite_pair(r[k]) for k in ("submitted", "normalized", "projected", "q")
        ]
        check(
            np.max(np.abs(submitted)) <= 1 and np.max(np.abs(normalized)) <= 1,
            "first action outside Box",
        )
        check(
            np.allclose(submitted, normalized, rtol=0, atol=2e-7),
            "SB3 action normalization",
        )
        check(
            np.allclose(
                submitted / max(1.0, np.linalg.norm(submitted)),
                projected,
                atol=1e-12,
                rtol=0,
            ),
            "actuator projection",
        )
        if cmd == "hold":
            check((submitted == 0).all(), "hold command")
        a = (sid, seed, cmd)
        constant = (tuple(submitted), tuple(normalized), tuple(projected), tuple(q))
        check(
            fixed.setdefault(a, constant) == constant,
            "command or critic changed across draws",
        )
        alpha, gamma = r["alpha"], r["gamma"]
        check(
            np.isfinite(alpha)
            and alpha > 0
            and 0 < gamma <= 1
            and temps.setdefault(seed, (alpha, gamma)) == (alpha, gamma),
            "frozen alpha/gamma",
        )
        check(r["outcome"] in TERMINAL, "unexpected terminal or truncated suffix")
        hard = TERMINAL[r["outcome"]] * gamma ** (r["steps"] - 1)
        check(
            abs(hard - r["hard"]) < 1e-10
            and abs(r["hard"] + r["discounted_entropy"] - r["soft"]) < 1e-10,
            "return accounting",
        )
        future = np.asarray(r["future_logp"], dtype=float)
        check(
            future.shape == (r["steps"] - 1,) and np.isfinite(future).all(),
            "future density census",
        )
        entropy = -sum(gamma**j * alpha * lp for j, lp in enumerate(future, 1))
        check(
            abs(entropy - r["discounted_entropy"]) < 1e-10
            and abs(hard + entropy - r["soft"]) < 1e-10,
            "native soft continuation",
        )
        if r["steps"] == 1:
            check(r["discounted_entropy"] == 0, "entropy on fixed first command")
        check(rep not in groups[a], "duplicate suffix")
        groups[a][rep] = r
    for sid in states:
        for seed in cfg["actors"]:
            for cmd in COMMANDS:
                check(
                    set(groups[sid, seed, cmd]) == set(range(4)),
                    "missing paired continuation",
                )
    return groups, temps


def accounting(folder, cfg, attempts, states, groups):
    receipt = json.loads((folder / "complete.json").read_bytes())
    plan = json.loads((folder / "branch_plan.json").read_bytes())
    counts = defaultdict(Counter)
    expected_branch = Counter()
    episodes = defaultdict(deque)
    lo, hi = cfg["physical_ids"]["prefix"]
    check(
        plan["allocations"]["prefix"] == dict(start=lo, stop=hi, phase="eval"),
        "branch allocation",
    )
    expected_cfg_digest = {sha256(canonical(cfg)).hexdigest()}
    source_cfg = Path(__file__).with_name("joint-ranking.json")
    if source_cfg.exists() and json.loads(source_cfg.read_bytes()) == cfg:
        expected_cfg_digest.add(file_sha(source_cfg))
    check(
        plan["inputs"].get("results/r2_wave2/joint-ranking.json")
        in expected_cfg_digest,
        "unbound branch plan",
    )
    entry = json.loads((folder.parent / "entry.json").read_bytes())
    manifest = json.loads((folder / "shared-prefix-manifest.json").read_bytes())
    check(
        manifest["source_commit"] == entry["source"] == plan["source_commit"]
        and len(entry["source"]) == 40
        and all(c in "0123456789abcdef" for c in entry["source"]),
        "shared prefix source mismatch",
    )
    check(
        manifest["reservation_sha256"] == entry["registration_sha256"]
        and hash_token(entry["registration_sha256"]),
        "shared prefix reservation mismatch",
    )
    check(
        manifest["prefixes"] == list(rows(folder / "prefixes.jsonl")),
        "shared prefix manifest differs from verified 64 rows",
    )
    for r in attempts:
        opp = STRATA[(r["sid"] - lo) % 4][1]
        counts[opp + "-prefix"].update(eval_resets=1, eval_steps=r["steps"])
        episodes[opp + "-prefix"].append(("eval_resets", r["sid"], r["steps"]))
    for (sid, seed, cmd), reps in groups.items():
        p = states[sid]
        cell = p["opponent"] + "-" + seed
        for r in reps.values():
            counts[cell].update(branch_restores=1, eval_steps=r["steps"])
            episodes[cell].append(("branch_restores", sid, r["steps"]))
            expected_branch[
                cell,
                sid,
                len(p["commands"]),
                p["state"]["prefix_sha256"],
                p["opponent"] + "-prefix",
            ] += 1
    check(
        set(receipt["frozen"]) == set(cfg["actors"])
        and all(hash_token(v) for v in receipt["frozen"].values())
        and receipt["updates"] == 0,
        "frozen panel or update census",
    )
    check(set(plan["cells"]) == set(receipt["per_cell"]) == set(counts), "cell census")
    actual = Counter()
    for cell, totals in counts.items():
        reported = receipt["per_cell"][cell]
        check(
            set(reported) == set(plan["limits"])
            and all(
                v == totals[k] and 0 <= v <= plan["cells"][cell]["limits"][k]
                for k, v in reported.items()
            ),
            "cell counter mismatch",
        )
        actual.update(totals)
    check(
        set(receipt["actual"]) == set(plan["limits"])
        and all(
            v == actual[k] and 0 <= v <= plan["limits"][k]
            for k, v in receipt["actual"].items()
        ),
        "global counters",
    )
    check(
        actual["branch_restores"] == 2304
        and actual["eval_resets"] <= 128
        and sum(v["eval_steps"] for k, v in counts.items() if k.endswith("-prefix"))
        <= 20480
        and sum(v["eval_steps"] for k, v in counts.items() if not k.endswith("-prefix"))
        <= 368640,
        "physical work bounds",
    )
    observed = defaultdict(Counter)
    steps_remaining = Counter()
    restored = Counter()
    ledger = iter(rows(folder / "usage.jsonl"))
    events = 0
    for begin in ledger:
        end = next(ledger, None)
        check(
            begin.pop("event") == "begin" and end and end.pop("event") == "completed",
            "unpaired counter event",
        )
        seconds = end.pop("seconds")
        check(
            np.isfinite(seconds)
            and seconds >= 0
            and end == begin
            and begin["cell"] in counts,
            "counter event mismatch",
        )
        cell, debit = begin["cell"], begin["counts"]
        check(
            len(debit) == 1
            and list(debit.values()) == [1]
            and list(debit)[0] in ("branch_restores", "eval_resets", "eval_steps"),
            "unexpected operation",
        )
        observed[cell].update(debit)
        if "eval_steps" in debit:
            check(steps_remaining[cell] > 0, "unassigned journal transition")
            steps_remaining[cell] -= 1
        else:
            check(
                steps_remaining[cell] == 0 and episodes[cell],
                "incomplete journal episode",
            )
            operation, expected_sid, horizon = episodes[cell].popleft()
            check(operation in debit, "journal start operation")
            steps_remaining[cell] = horizon
        if "branch_restores" in debit:
            b = begin["branch"]
            check(b["scenario_id"] == expected_sid, "restore chronology")
            restored[
                cell, b["scenario_id"], b["step"], b["prefix"], b["origin_cell"]
            ] += 1
        else:
            check("branch" not in begin, "spurious branch")
        events += 1
    check(
        not any(episodes.values()) and not any(steps_remaining.values()),
        "unfinished journal episodes",
    )
    check(
        observed == counts and restored == expected_branch,
        "usage journal or restore token mismatch",
    )
    return {
        "prefix_encounters": len(attempts),
        "eligible_shared_prefixes": 64,
        "ranked_prefixes": 48,
        "prefix_steps": sum(a["steps"] for a in attempts),
        "suffixes": actual["branch_restores"],
        "suffix_steps": sum(
            v["eval_steps"] for k, v in counts.items() if not k.endswith("-prefix")
        ),
        "completed_counter_events": events,
        "per_cell": receipt["per_cell"],
        "frozen_policy_weight_sha256": receipt["frozen"],
    }


def state_features(groups, sid, seed):
    features = {"total_pairs": 6.0}
    values = {}
    for cmd in COMMANDS:
        r = groups[sid, seed, cmd]
        means = {k: sum(r[i][k] for i in range(4)) / 4 for k in ("hard", "soft")}
        q1, q2 = r[0]["q"]
        values[cmd] = (min(q1, q2), r[0]["projected"], means)
        for k, v in dict(**means, q1=q1, q2=q2, qmin=min(q1, q2)).items():
            features[f"command/{cmd}/{k}"] = v
    pairs = Counter()
    for a, b in combinations(COMMANDS, 2):
        qa, pa, ra = values[a]
        qb, pb, rb = values[b]
        duplicate = np.max(np.abs(np.asarray(pa) - pb)) <= PROJECTED_ATOL
        qtied = abs(qa - qb) <= ATOL
        pairs["projected_duplicates"] += int(duplicate)
        pairs["qmin_ties"] += int(qtied)
        for key in ("hard", "soft"):
            difference = ra[key] - rb[key]
            rtied = abs(difference) <= ATOL
            inform = not (duplicate or qtied or rtied)
            correct = inform and ((qa > qb) == (difference > 0))
            pairs[key + "/return_ties"] += int(rtied)
            pairs[key + "/informative"] += int(inform)
            pairs[key + "/concordant"] += int(correct)
    return dict(features, **pairs)


def interval(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return [None, None]
    return np.quantile(finite, [0.025, 0.975]).tolist()


def estimate(value, draws):
    return {"mean": float(value), "ci95": interval(draws)}


def ratio(numerator, denominator, samples_n, samples_d):
    boot = np.full(len(samples_n), np.nan)
    np.divide(samples_n, samples_d, out=boot, where=samples_d > 0)
    return {
        "numerator": int(round(numerator)),
        "denominator": int(round(denominator)),
        "fraction": float(numerator / denominator) if denominator else None,
        "ci95": interval(boot),
        "defined_bootstrap_draws": int(np.isfinite(boot).sum()),
    }


def summarize(table, names, resamples, ids, seeds):
    # table axes are physical start, frozen policy, scalar feature.
    local = table[np.ix_(ids, seeds, range(len(names)))].sum(axis=1)
    total = dict(zip(names, local.sum(axis=0)))
    sim = dict(zip(names, (resamples[:, ids] @ local).T))
    count = len(ids) * len(seeds)
    result = {"physical_starts": len(ids), "seed_state_cells": count, "commands": {}}
    for cmd in COMMANDS:
        metrics = {}
        for k in ("hard", "soft", "q1", "q2", "qmin"):
            name = "command/" + cmd + "/" + k
            metrics[k] = estimate(total[name] / count, sim[name] / count)
        result["commands"][cmd] = metrics

    def rate(k, base="total_pairs"):
        return ratio(total[k], total[base], sim[k], sim[base])

    result["comparisons"] = {
        "projected_duplicate": rate("projected_duplicates"),
        "qmin_tie": rate("qmin_ties"),
    }
    for k in ("hard", "soft"):
        result["comparisons"][k] = {
            "return_tie": rate(k + "/return_ties"),
            "informative": rate(k + "/informative"),
            "concordant_given_informative": rate(k + "/concordant", k + "/informative"),
            "concordant_among_all_pairs": rate(k + "/concordant"),
            "discordant_count": int(
                total[k + "/informative"] - total[k + "/concordant"]
            ),
        }
    return result


def analyze(folder, cfg):
    folder = Path(folder)
    check(
        len(cfg["actors"]) == 3 and all(hash_token(x) for x in cfg["actors"].values()),
        "endpoint panel",
    )
    attempts, states = prefix_census(folder, cfg)
    groups, temps = suffix_census(folder, cfg, states)
    usage = accounting(folder, cfg, attempts, states, groups)
    seeds = sorted(cfg["actors"])
    ids = sorted(states)
    first = state_features(groups, ids[0], seeds[0])
    names = list(first)
    features = np.array(
        [
            [
                [f[name] for name in names]
                for f in (state_features(groups, sid, seed) for seed in seeds)
            ]
            for sid in ids
        ]
    )
    rng = np.random.default_rng(cfg["rng_domains"]["bootstrap"][0])
    resamples = np.zeros((N_BOOT, len(ids)), dtype=float)
    for s in STRATA:
        ix = [
            i
            for i, sid in enumerate(ids)
            if (states[sid]["phase"], states[sid]["opponent"]) == s
        ]
        resamples[:, ix] = rng.multinomial(
            len(ix), np.full(len(ix), 1.0 / len(ix)), N_BOOT
        )
    panels = {}
    for label, seed_indices in [(seed, [i]) for i, seed in enumerate(seeds)] + [
        ("equal_panel", list(range(3)))
    ]:
        panels[label] = {}
        for phase in ["all", *PHASES]:
            ix = [
                i
                for i, sid in enumerate(ids)
                if phase == "all" or states[sid]["phase"] == phase
            ]
            panels[label][phase] = summarize(
                features, names, resamples, ix, seed_indices
            )
    file_names = [
        "branch_plan.json",
        "complete.json",
        "prefix_attempts.jsonl",
        "prefixes.jsonl",
        "suffixes.jsonl",
        "usage.jsonl",
        "shared-prefix-manifest.json",
        "../entry.json",
    ]
    return dict(
        census=usage,
        checkpoint_sha256=cfg["actors"],
        frozen_temperature_and_discount={
            s: {"alpha": a, "gamma": g} for s, (a, g) in temps.items()
        },
        input_sha256={path: file_sha(folder / path) for path in file_names},
        estimates=panels,
        method={
            "bootstrap_draws": N_BOOT,
            "bootstrap_seed": cfg["rng_domains"]["bootstrap"][0],
            "projected_duplicate_max_absolute_difference": PROJECTED_ATOL,
            "q_and_return_absolute_tie_tolerance": ATOL,
            "returns": "Four coupled continuations averaged per fixed state, command and frozen critic panel. Exclude fixed first command from discounted entropy.",
            "concordance": "Six unordered command pairs per state and seed. Exclude effective-action duplicates and Q or return ties from the informative denominator. Also report concordant counts over all pairs.",
            "equal_panel": "Each start contributes all three fixed seed panels equally. Concordance pools pair counts; the conditional concordance denominator is jointly informative pairs.",
            "interval": "95% percentile intervals from whole physical starts resampled within phase by opponent, carrying all seeds, commands and four draws together. Conditional on panels and innovation schedule. Undefined ratios are null.",
            "scope": "Sampled continuation rankings have Monte Carlo error. They cannot identify true Q or historical optimization causality.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "config",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("joint-ranking.json"),
    )
    args = parser.parse_args()
    print(
        json.dumps(
            analyze(args.folder, json.loads(args.config.read_bytes())),
            sort_keys=True,
            allow_nan=False,
        )
    )
