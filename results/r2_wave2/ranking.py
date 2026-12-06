"""Produce shared reproducible prefixes and branch the official SAC critics with R7."""

from dataclasses import asdict
import hashlib
import json
import subprocess

import numpy as np
import torch
from policies import ROOT, action, append, endpoint_panel, weights, write
from football_rl.env import bounded_action
from football_rl.evaluation import greedy, positioning_keeper, stationary
from football_rl.research.lifecycle import Execution
from football_rl.research.protocol import Plan, COUNTERS, canonical, digest


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x


def witness(env):
    e = env.env
    return plain(
        dict(
            variant=asdict(e.variant),
            config=vars(e.config),
            physics="baseline-v1",
            scenario=asdict(e.scenario),
            scenario_id=e.scenario_id,
            opponent=e.opponent_id,
            steering=asdict(e.steering) if e.steering is not None else None,
            state=asdict(e.state),
            release=asdict(e.release) if e.release is not None else None,
            incoming_ball_v=e.incoming_ball_v,
            trigger_ttc=e.trigger_ttc,
            feint=e.feint,
            contact_enabled=e.contact_enabled,
            observation=e._observation(),
            info=env.last_info,
            prefix_sha256=env.possession_prefix.hexdigest(),
            generators=[
                x.np_random.bit_generator.state
                for x in (e, e.action_space, e.observation_space)
            ],
        )
    )


def make_plan(cfg):
    lo, hi = cfg["physical_ids"]["prefix"]
    cells = {}
    streams = {k: v[0] for k, v in cfg["rng_domains"].items()}
    for opponent in ("direct", "dribbling"):
        for role in ["prefix", *cfg["actors"]]:
            counts = dict.fromkeys((*COUNTERS, "branch_restores"), 0)
            if role == "prefix":
                counts.update(eval_resets=64, eval_steps=10240)
            else:
                counts.update(branch_restores=384, eval_steps=61440)
            cells[f"{opponent}-{role}"] = dict(
                variant=dict(
                    name="baseline-v1", opponent=opponent, arm="A0", sigma_degrees=0
                ),
                allocations=["prefix"],
                streams=list(streams),
                limits=counts,
            )
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    path = "results/r2_wave2/joint-ranking.json"
    return Plan.from_dict(
        dict(
            schema="football-research/v1",
            study="joint-ranking",
            kind="study",
            source_commit=source,
            protocol=path,
            inputs={path: digest((ROOT / path).read_bytes())},
            cells=cells,
            allocations={"prefix": dict(start=lo, stop=hi, phase="eval")},
            streams=streams,
            limits={
                k: sum(cell["limits"][k] for cell in cells.values()) for k in counts
            },
            wall_seconds=760,
            min_free_bytes=2**30,
        )
    )


def prefix(env, sid, offset, seed, phase):
    obs, _ = env.reset(seed=seed, options={"scenario_id": sid})
    # Explicit space seeds make the full branch witness portable, even for lazy Gym generators.
    for i, space in enumerate([env.env.action_space, env.env.observation_space]):
        space.seed(int(np.random.SeedSequence([seed, i + 1]).generate_state(1)[0]))
    actions = []
    trace = hashlib.sha256()
    goalstep = 1 + 4 * ((offset // 4) % 4)
    command = stationary if offset // 4 % 2 == 0 else greedy(env.env.config)
    while True:
        s = env.env.state
        if (phase == "possession" and not s.shot and s.steps == goalstep) or (
            phase == "flight" and s.shot
        ):
            state = witness(env)
            trace.update(np.asarray(obs, dtype="<f4").tobytes())
            row = dict(
                sid=sid,
                phase=phase,
                opponent=env.env.opponent_id,
                reset_seed=seed,
                reset_options={"scenario_id": sid},
                trace_sha256=trace.hexdigest(),
                commands=actions,
                state=state,
                state_sha256=digest(canonical(state)),
            )
            return env.snapshot(), obs, row
        if s.shot and phase == "possession":
            return (
                None,
                None,
                dict(sid=sid, phase=phase, reason="early-release", steps=s.steps),
            )
        cmd = command(obs).astype("<f4")
        trace.update(np.asarray(obs, dtype="<f4").tobytes())
        trace.update(cmd.tobytes())
        actions.append(cmd.tolist())
        obs, _, terminal, trunc, info = env.step(cmd)
        if terminal or trunc:
            return (
                None,
                None,
                dict(sid=sid, phase=phase, reason=info["outcome"], steps=info["steps"]),
            )


def suffix(env, first, model, z):
    gamma, alpha = model.gamma, float(model.log_ent_coef.exp().item())
    hard = entropy = 0.0
    future_logp = []
    cmd = first
    for j in range(160):
        obs, r, term, trunc, info = env.step(cmd)
        hard += gamma**j * float(r)
        if term or trunc:
            assert not trunc
            return dict(
                steps=j + 1,
                outcome=info["outcome"],
                hard=hard,
                soft=hard + entropy,
                discounted_entropy=entropy,
                future_logp=future_logp,
            )
        cmd, lp = action(model.actor, obs, z[j], density=True)
        future_logp.append(lp)
        entropy -= gamma ** (j + 1) * alpha * lp
    raise AssertionError("Suffix horizon")


@torch.inference_mode()
def run(out, cfg):
    out.mkdir(parents=True, exist_ok=False)
    models = endpoint_panel(cfg)
    frozen = {k: weights(m.policy) for k, m in models.items()}
    plan = make_plan(cfg)
    write(out / "branch_plan.json", plan.spec)
    run = Execution(plan, out)
    envs = {c: run.environment(c, "prefix") for c in plan.spec["cells"]}
    start, stop = cfg["physical_ids"]["prefix"]
    selected = {}
    roles = [
        (phase, opp)
        for phase in ("possession", "flight")
        for opp in ("direct", "dribbling")
    ]
    with (
        (out / "prefixes.jsonl").open("x") as pf,
        (out / "prefix_attempts.jsonl").open("x") as af,
        (out / "suffixes.jsonl").open("x") as sf,
    ):
        for idx, sid in enumerate(range(start, stop)):
            phase, opp = roles[idx % 4]
            count = selected.get((phase, opp), 0)
            if count == 16:
                continue
            token, obs, row = prefix(
                envs[opp + "-prefix"],
                sid,
                idx,
                cfg["rng_domains"]["prefix_sim"][0] + idx,
                phase,
            )
            append(
                af,
                dict(
                    sid=sid,
                    eligible=token is not None,
                    steps=len(row["commands"]) if token else row["steps"],
                    reason="selected" if token else row["reason"],
                ),
            )
            if token is None:
                continue
            selected[phase, opp] = count + 1
            row.update(sac_subset=count < 12, ordinal=count)
            row["record_sha256"] = digest(canonical(row))
            append(pf, row)
            if count >= 12:
                continue
            for seed, m in models.items():
                e = envs[opp + "-" + seed]
                commands = dict(
                    actor=action(m.actor, obs)[0],
                    greedy=greedy(e.env.config)(obs),
                    rush=positioning_keeper(e.env.config, "rush")(obs),
                    hold=stationary(obs),
                )
                for name, cmd in commands.items():
                    # SB3 learns on normalized replay actions before environment projection.
                    unit = m.policy.scale_action(cmd)
                    q = m.critic(
                        torch.as_tensor(obs[None]), torch.as_tensor(unit[None])
                    )
                    qs = [float(t.item()) for t in q]
                    for rep in range(4):
                        obs2, _ = e.restore(token)
                        assert (
                            np.array_equal(obs, obs2)
                            and digest(canonical(witness(e))) == row["state_sha256"]
                        )
                        z = (
                            np.random.default_rng(
                                [cfg["rng_domains"]["continuation"][0] + rep, sid]
                            )
                            .standard_normal((160, 2))
                            .astype("<f4")
                        )
                        result = suffix(e, cmd, m, z)
                        append(
                            sf,
                            dict(
                                sid=sid,
                                phase=phase,
                                opponent=opp,
                                state_sha256=row["state_sha256"],
                                seed=seed,
                                command=name,
                                submitted=cmd.tolist(),
                                normalized=unit.tolist(),
                                projected=bounded_action(cmd).tolist(),
                                q=qs,
                                rep=rep,
                                noise_sha256=hashlib.sha256(z.tobytes()).hexdigest(),
                                alpha=float(m.log_ent_coef.exp().item()),
                                gamma=m.gamma,
                                **result,
                            ),
                        )
    assert all(selected.get(k, 0) == 16 for k in roles)
    entry = json.loads((out.parent / "entry.json").read_bytes())
    write(
        out / "shared-prefix-manifest.json",
        dict(
            source_commit=entry["source"],
            reservation_sha256=entry["registration_sha256"],
            prefixes=[
                json.loads(line)
                for line in (out / "prefixes.jsonl").read_text().splitlines()
            ],
        ),
    )
    assert run.actual["branch_restores"] == 2304 and all(
        weights(models[k].policy) == v for k, v in frozen.items()
    )
    write(
        out / "complete.json",
        dict(per_cell=run.per_cell, actual=run.actual, frozen=frozen, updates=0),
    )
