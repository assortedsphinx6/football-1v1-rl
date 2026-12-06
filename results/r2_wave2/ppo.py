"""Six supervised-initialization PPO cells. Scientific entry is the sealed outer supervisor."""

from collections import Counter
import hashlib
import json
import random
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv
from football_rl.official import learner_state, rng_state, verify_model
from football_rl.ppo_actions import TransformedPolicy, TransformedPPO
from football_rl.training import bounded_prediction

STEPS = (0, 2048, 10240, 20480, 40960)
ARMS = ("control", "demo")
DATA = ROOT / "results/m4_dataset/transitions.npz"
DATA_SHA = "9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2"
CONFIG = ROOT / "configs/m3_official.json"
CONFIG_SHA = "ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_bytes())


def tensor_hash(items):
    h = hashlib.sha256()
    for name, t in items:
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def demos():
    require(digest(DATA) == DATA_SHA, "demonstration dataset hash")
    with np.load(DATA) as a:
        keep = (a["split"] == 0) & np.isin(a["behavior"], (0, 1))
        require(
            keep.sum() == 5194 and (a["behavior"][keep] == 0).sum() == 3483,
            "demonstration census",
        )
        return torch.from_numpy(a["obs"][keep]), torch.from_numpy(a["action"][keep])


def prefit(policy, obs, actions, seed, batches):
    require(not policy.optimizer.state, "native optimizer must be fresh")
    params = dict(policy.named_parameters())
    actor = {
        n: p
        for n, p in params.items()
        if n.startswith(("mlp_extractor.policy_net.", "action_net."))
    }
    require(
        actor
        and set(params) - set(actor)
        == {
            n
            for n in params
            if n == "log_std"
            or n.startswith(("mlp_extractor.value_net.", "value_net."))
        },
        "policy parameter ownership",
    )
    critic = [(n, p) for n, p in params.items() if n not in actor and n != "log_std"]
    before = dict(
        critic=tensor_hash(critic),
        log_std=tensor_hash([("log_std", policy.log_std)]),
        actor=tensor_hash(actor.items()),
    )
    sampler = np.random.default_rng(seed)
    if batches:
        opt = torch.optim.Adam(actor.values(), lr=0.0003)
        for _ in range(batches):
            idx = sampler.integers(len(obs), size=128)
            # B3's deterministic submitted action is tanh of its unsquashed Gaussian mean.
            mu = policy.get_distribution(obs[idx]).distribution.mean
            loss = (mu.tanh() - actions[idx]).square().mean()
            require(torch.isfinite(loss).item(), "nonfinite supervised objective")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        opt.zero_grad(set_to_none=True)
        require(
            all(int(s["step"].item()) == batches for s in opt.state.values()),
            "supervised Adam count",
        )
    require(
        not policy.optimizer.state and all(p.grad is None for p in params.values()),
        "prefit leaked native gradient or Adam state",
    )
    require(
        before["critic"] == tensor_hash(critic)
        and before["log_std"] == tensor_hash([("log_std", policy.log_std)]),
        "critic or scale drifted",
    )
    return dict(
        **before,
        postfit_actor=tensor_hash(actor.items()),
        supervised_updates=batches,
        supervised_row_draws=batches * 128,
    )


class TrainingEnv(FootballEnv):
    def __init__(self, pitch, seed, bank, ledger):
        super().__init__(pitch)
        self.stream = np.random.default_rng(seed)
        self.train_bank = bank
        self.ledger = ledger
        self.total = 0
        self.resets = 0

    def reset(self, **kwargs):
        sid = int(self.stream.integers(*self.train_bank))
        self.fixed_opponent = ("direct", "dribbling")[sid % 2]
        self.resets += 1
        self.last_sid = sid
        return super().reset(seed=sid, options={"scenario_id": sid})

    def step(self, action):
        require(self.total < STEPS[-1], "online transition ceiling")
        result = super().step(action)
        self.total += 1
        _, _, terminal, trunc, info = result
        require(not trunc, "training truncation")
        if terminal:
            self.ledger.write(
                json.dumps([self.total, self.last_sid, info["steps"], info["outcome"]])
                + "\n"
            )
        return result


def evaluate(model, pitch, bank, adaptive, ledger):
    envs = [
        FootballEnv(pitch, opponent=k)
        for k in (("adaptive", "adaptive") if adaptive else ("direct", "dribbling"))
    ]
    count = 0
    with ledger.open("x", buffering=1) as log, torch.inference_mode():
        for sid in range(*bank):
            env = envs[sid % 2]
            obs, info = env.reset(seed=sid, options={"scenario_id": sid})
            require(
                info["scenario_id"] == sid
                and info["opponent_id"] == env.fixed_opponent,
                "evaluation reset binding",
            )
            for i in range(1, 161):
                obs, _, term, trunc, info = env.step(bounded_prediction(model, obs))
                require(not trunc, "evaluation truncation")
                if term:
                    log.write(json.dumps([sid, i, info["outcome"]]) + "\n")
                    count += i
                    break
            else:
                raise ValueError("evaluation horizon")
    return count


def adam_steps(model):
    state = model.policy.optimizer.state
    if not state:
        return 0
    steps = {int(s["step"]) for s in state.values()}
    require(
        len(state) == len(list(model.policy.parameters())) and len(steps) == 1,
        "native optimizer counter disagreement",
    )
    return steps.pop()


def run_cell(
    folder,
    *,
    seed,
    reset_seed,
    fit_seed,
    online_seed,
    treatment,
    train,
    diagnostic,
    fresh,
    adaptive,
):
    require(digest(CONFIG) == CONFIG_SHA, "native config identity")
    cfg = read(CONFIG)
    pitch = PitchConfig(**cfg["pitch"])
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    require(
        (diagnostic[1] - diagnostic[0], fresh[1] - fresh[0], adaptive[1] - adaptive[0])
        == (64, 200, 100),
        "fixed evaluation census",
    )
    with (folder / "training.jsonl").open("x", buffering=1) as log:
        env = TrainingEnv(pitch, reset_seed, train, log)
        model = TransformedPPO(
            TransformedPolicy, env, device="cpu", seed=seed, **cfg["ppo"]
        )
        verify_model(model, cfg, "ppo", seed, 0)
        model.get_env().seed(reset_seed)
        rng = rng_state(model)
        initial = learner_state(model)
        started = monotonic()
        # Control has no supervised draws or demonstration observations.
        obs, actions = demos() if treatment else (None, None)
        fit = prefit(model.policy, obs, actions, fit_seed, 2000 if treatment else 0)
        fit_seconds = monotonic() - started
        require(
            rng_state(model) == rng
            and adam_steps(model) == 0
            and env.total == env.resets == 0,
            "initialization isolation",
        )
        # Native Gaussian actions and minibatch permutations use a fresh paired online seed.
        random.seed(online_seed)
        np.random.seed(online_seed)
        torch.manual_seed(online_seed)
        online_rng = rng_state(model)
        peer = folder.parent / ("control" if treatment else "demo") / "initial.json"
        if peer.is_file():
            baseline = read(peer)
            require(
                baseline["rng"] == rng
                and baseline["initial"] == initial
                and baseline["online_rng"] == online_rng
                and all(
                    fit[k] == baseline["fit"][k] for k in ("actor", "critic", "log_std")
                ),
                "peer differs before collection",
            )
        write(
            folder / "initial.json",
            dict(
                seed=seed,
                reset=reset_seed,
                fit_seed=fit_seed,
                online_seed=online_seed,
                online_rng=online_rng,
                initial=initial,
                rng=rng,
                fit=fit,
                fit_seconds=fit_seconds,
                native_updates=0,
            ),
        )
        training_seconds = evaluation_seconds = 0.0
        eval_steps = 0
        for step in STEPS:
            if step:
                started = monotonic()
                model.learn(step - model.num_timesteps, reset_num_timesteps=False)
                training_seconds += monotonic() - started
            verify_model(model, cfg, "ppo", seed, step)
            require(env.total == step, "training census")
            native = adam_steps(model)
            require(native <= step // 2048 * 80, "native optimizer cap")
            before = learner_state(model)
            rng = rng_state(model)
            stream = env.stream.bit_generator.state
            checkpoint = folder / f"model-{step}.zip"
            model.save(checkpoint)
            started = monotonic()
            counts = {}
            for key, bounds in [("diagnostic", diagnostic)] + (
                [("fresh", fresh), ("adaptive", adaptive)] if step == STEPS[-1] else []
            ):
                counts[key] = evaluate(
                    model,
                    pitch,
                    bounds,
                    key == "adaptive",
                    folder / f"{step}-{key}.jsonl",
                )
            evaluation_seconds += monotonic() - started
            eval_steps += sum(counts.values())
            require(
                learner_state(model) == before
                and rng_state(model) == rng
                and env.stream.bit_generator.state == stream
                and adam_steps(model) == native,
                "evaluation isolation",
            )
            write(
                folder / f"checkpoint-{step}.json",
                dict(
                    step=step,
                    learner=before,
                    updated_rows=native * 256,
                    adam=native,
                    sb3_epochs=model._n_updates,
                    model_zip_sha256=digest(checkpoint),
                    evaluation_steps=counts,
                    training_seconds=training_seconds,
                    evaluation_seconds=evaluation_seconds,
                ),
            )
        write(
            folder / "cell.json",
            dict(
                train_steps=env.total,
                eval_steps=eval_steps,
                native_adam=native,
                native_epochs=model._n_updates,
                native_rows=native * 256,
                train_resets=env.resets,
                last_train_scenario=env.last_sid,
                supervised_updates=fit["supervised_updates"],
                supervised_rows=fit["supervised_row_draws"],
                train_seconds=training_seconds,
                eval_seconds=evaluation_seconds,
            ),
        )


def outcomes(path, bounds):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(
        [r[0] for r in rows] == list(range(*bounds))
        and all(
            1 <= r[1] <= 160 and r[2] in ("goal", "interception", "save", "miss")
            for r in rows
        ),
        "incomplete or invalid terminal ledger",
    )
    counts = Counter(row[2] for row in rows)
    return rows, dict(
        assigned=len(rows),
        steps=sum(row[1] for row in rows),
        **{k: counts[k] for k in ("goal", "interception", "save", "miss")},
        prevention=len(rows) - counts["goal"],
    )


def terminal_effects(panel, bootstrap_seed):
    """Whole common IDs resampled across all six policies. Stratify by opponent for fresh IID."""
    result = {}
    for bank in ("fresh", "adaptive"):
        deltas = []
        for control, demo in panel:

            def indicators(rows):
                return np.array(
                    [
                        [float(r[2] == "interception"), float(r[2] != "goal")]
                        for r in rows
                    ]
                )

            deltas.append(indicators(demo[bank]) - indicators(control[bank]))
        d = np.array(deltas)
        n = d.shape[1]
        rng = np.random.default_rng(bootstrap_seed + int(bank == "adaptive"))
        weights = np.zeros((20000, n))
        strata = (
            (np.arange(n),)
            if bank == "adaptive"
            else (np.arange(0, n, 2), np.arange(1, n, 2))
        )
        for ids in strata:
            weights[:, ids] = rng.multinomial(
                len(ids), np.full(len(ids), 1 / len(ids)), size=len(weights)
            )
        estimates = []
        for rows in [*d, d.mean(axis=0)]:
            ci = np.percentile(100 * weights @ rows / n, [2.5, 97.5], axis=0)
            estimates.append(
                {
                    k: dict(
                        estimate_pp=float(100 * rows[:, i].mean()),
                        ci95_pp=ci[:, i].tolist(),
                    )
                    for i, k in enumerate(("interception", "prevention"))
                }
            )
        result[bank] = dict(pairs=estimates[:3], equal_pair=estimates[3])
    g = result["fresh"]
    result["passed"] = bool(
        g["equal_pair"]["interception"]["estimate_pp"] >= 5 - 1e-12
        and sum(c["interception"]["estimate_pp"] > 0 for c in g["pairs"]) >= 2
        and g["equal_pair"]["prevention"]["estimate_pp"] >= -1e-12
    )
    return result


def reconcile(out, config):
    banks = config["banks"]
    panel = []
    curves = []
    totals = Counter()
    for pair in config["pairs"]:
        prior = None
        grouped = []
        for arm in ARMS:
            folder = Path(out) / str(pair["seed"]) / arm
            initial = read(folder / "initial.json")
            pre = initial["fit"]
            witness = (
                initial["initial"],
                initial["rng"],
                initial["online_rng"],
                pre["actor"],
                pre["critic"],
                pre["log_std"],
            )
            if prior is None:
                prior = witness
            require(prior == witness, "paired native initialization or RNG mismatch")
            require(
                initial["native_updates"] == 0
                and pre["supervised_updates"] == (2000 if arm == "demo" else 0)
                and pre["supervised_row_draws"] == pre["supervised_updates"] * 128
                and (pre["actor"] != pre["postfit_actor"]) == (arm == "demo"),
                "paired fit census",
            )
            cell = read(folder / "cell.json")
            ledger = [
                json.loads(s)
                for s in (folder / "training.jsonl").read_bytes().splitlines()
            ]
            stream = np.random.default_rng(pair["reset"])
            ids = stream.integers(*banks["train"], size=cell["train_resets"])
            require(
                len(ids) == len(ledger) + 1 and ids[-1] == cell["last_train_scenario"],
                "partial episode reset",
            )
            require(
                [r[1] for r in ledger] == ids[:-1].tolist()
                and [r[0] for r in ledger] == np.cumsum([r[2] for r in ledger]).tolist()
                and ledger[-1][0] <= 40960
                and all(
                    r[3] in ("goal", "miss", "save", "interception") for r in ledger
                ),
                "training episode reconstruction",
            )
            terminal = {}
            e = 0
            initial_intercepts = set()
            for step in STEPS:
                check = read(folder / f"checkpoint-{step}.json")
                require(
                    check["step"] == step
                    and digest(folder / f"model-{step}.zip")
                    == check["model_zip_sha256"],
                    "checkpoint identity",
                )
                for bank in (
                    ("diagnostic", "fresh", "adaptive")
                    if step == STEPS[-1]
                    else ("diagnostic",)
                ):
                    rows, summary = outcomes(
                        folder / f"{step}-{bank}.jsonl", banks[bank]
                    )
                    require(
                        check["evaluation_steps"][bank] == summary["steps"],
                        "evaluation accounting",
                    )
                    e += summary["steps"]
                    totals["eval_encounters"] += len(rows)
                    curves.append(
                        dict(
                            seed=pair["seed"], arm=arm, step=step, bank=bank, **summary
                        )
                    )
                    if bank == "diagnostic":
                        intercepted = {r[0] for r in rows if r[2] == "interception"}
                        if step == 0:
                            initial_intercepts = intercepted
                        curves[-1].update(
                            initial_interceptions=len(initial_intercepts),
                            shared_with_initial=len(initial_intercepts & intercepted),
                            newly_intercepted_vs_initial=len(
                                intercepted - initial_intercepts
                            ),
                        )
                    if step == STEPS[-1]:
                        terminal[bank] = rows
            require(
                e == cell["eval_steps"]
                and cell["train_steps"] == 40960
                and check["adam"] == cell["native_adam"]
                and cell["native_rows"] == cell["native_adam"] * 256
                and cell["supervised_updates"] == pre["supervised_updates"]
                and cell["supervised_rows"] == pre["supervised_row_draws"],
                "cell accounting",
            )
            for k in (
                "eval_steps",
                "train_steps",
                "native_adam",
                "native_rows",
                "native_epochs",
                "supervised_rows",
                "supervised_updates",
            ):
                totals[k] += cell[k]
            grouped.append(terminal)
        panel.append(grouped)
    require(
        len(panel) == 3
        and totals["train_steps"] == 245760
        and totals["eval_encounters"] == 3720
        and totals["eval_steps"] <= 595200
        and totals["supervised_updates"] == 6000
        and totals["supervised_rows"] == 768000,
        "complete allocation",
    )
    return dict(
        totals=dict(totals),
        effects=terminal_effects(panel, config["bootstrap_seed"]),
        seeds=[p["seed"] for p in config["pairs"]],
        curves=curves,
    )


def run(out, config):
    out = Path(out)
    require(
        len({p["seed"] for p in config["pairs"]}) == len(config["pairs"]) == 3,
        "three distinct seeds",
    )
    out.mkdir(exist_ok=False, parents=True)
    for i, pair in enumerate(config["pairs"]):
        for arm in (ARMS if i % 2 == 0 else tuple(reversed(ARMS))):
            folder = out / str(pair["seed"]) / arm
            run_cell(
                folder,
                seed=pair["seed"],
                reset_seed=pair["reset"],
                fit_seed=pair["fit"],
                online_seed=pair["online"],
                treatment=(arm == "demo"),
                **config["banks"],
            )
    result = reconcile(out, config)
    write(out / "complete.json", result)
    return result
