"""Repeat the reviewed pilots and conditionally run one longer matched pair (explicit CLI)."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from stable_baselines3 import PPO

from .config import PitchConfig
from .env import REWARDS
from .evaluation import summarize
from .training import ALGORITHMS, TrainingTrace, train_run


class BufferAudit(TrainingTrace):
    """Compare SB3's real buffers with transitions seen at the vector env boundary."""

    def __init__(self, *, shaped=False, terminal_distance_reward=False):
        super().__init__()
        self.shaped = shaped
        self.terminal_distance_reward = terminal_distance_reward
        self.block = []
        self.advantages = []
        self.values = []
        self.starts_episode = True
        self.intervals = []

    def _on_step(self):
        super()._on_step()
        step = self.locals
        info = step["infos"][0]
        done = bool(step["dones"][0])
        timeout = info["TimeLimit.truncated"]
        assert done == (info["outcome"] != "ongoing") and timeout == (
            info["outcome"] == "truncated"
        )
        assert (
            info["bank"] == "train" and info["base_reward"] == REWARDS[info["outcome"]]
        )
        if self.terminal_distance_reward:
            d = info["terminal_distance"]
            expected = 2 * np.exp(-3 * d**2) - 1 if done and not timeout else 0.0
            assert abs(info["training_reward"] - expected) < 1e-12
            assert step["rewards"][0] == np.float32(info["training_reward"])
        elif self.shaped:
            expected = (
                info["base_reward"]
                + self.model.gamma * info["phi_next"]
                - info["phi_current"]
            )
            assert info["shaped_reward"] == expected
            assert step["rewards"][0] == np.float32(expected)
        else:
            assert (
                "shaped_reward" not in info
                and step["rewards"][0] == info["base_reward"]
            )
        obs = info["terminal_observation"] if done else step["new_obs"][0]
        sent = (
            step["clipped_actions"][0]
            if isinstance(self.model, PPO)
            else step["actions"][0]
        )
        self.block.append(
            (
                step["actions"][0],
                sent,
                step["rewards"][0],
                done,
                timeout,
                self.starts_episode,
                obs,
            )
        )
        self.starts_episode = done
        return True

    def _on_rollout_end(self):
        if not isinstance(self.model, PPO):
            return
        buf = self.model.rollout_buffer
        raw, sent, rewards, dones, timeouts, starts, next_obs = map(
            np.asarray, zip(*self.block[-buf.buffer_size :])
        )
        np.testing.assert_array_equal(buf.actions[:, 0], raw)
        np.testing.assert_array_equal(np.clip(raw, -1, 1), sent)
        np.testing.assert_array_equal(buf.episode_starts[:, 0], starts)
        # SB3 adds gamma * V(final observation) to the PPO buffer reward only on timeout.
        # The rollout-end hook runs before any update to the policy that collected it.
        for i in np.flatnonzero(timeouts):
            tensor, _ = self.model.policy.obs_to_tensor(next_obs[i])
            with torch.no_grad():
                final_value = self.model.policy.predict_values(tensor)[0]
                bootstrap = (self.model.gamma * final_value).item()
            rewards[i] += np.float32(bootstrap)
        np.testing.assert_array_equal(buf.rewards[:, 0], rewards)
        np.testing.assert_allclose(buf.returns[dones, 0], rewards[dones], atol=1e-6)
        self.advantages.extend(buf.advantages[:, 0])
        self.values.extend(buf.values[:, 0])

    def _on_training_end(self):
        raw, sent, rewards, dones, timeouts, _, next_obs = map(
            np.asarray, zip(*self.block)
        )
        assert np.isfinite(sent).all() and np.abs(sent).max() <= 1
        row = dict(
            transitions=self.num_timesteps,
            checked=len(raw),
            terminals=int(dones.sum()),
            timeouts=int(timeouts.sum()),
            component_clip_rate=float((np.abs(raw) > 1).any(axis=1).mean()),
        )
        if isinstance(self.model, PPO):
            adv, value = np.array(self.advantages), np.array(self.values)
            row.update(
                advantage_mean=float(adv.mean()),
                advantage_sd=float(adv.std()),
                advantage_positive=float((adv > 0).mean()),
                value_mean=float(value.mean()),
                value_sd=float(value.std()),
                terminal_advantage_mean=(
                    float(adv[dones].mean()) if dones.any() else None
                ),
            )
            self.advantages.clear()
            self.values.clear()
        else:
            buf = self.model.replay_buffer
            indexes = np.arange(buf.pos - len(raw), buf.pos) % buf.buffer_size
            np.testing.assert_allclose(
                buf.actions[indexes, 0], sent, atol=1.2e-7, rtol=0
            )
            for stored, expected in (
                (buf.rewards, rewards),
                (buf.dones, dones),
                (buf.timeouts, timeouts),
                (buf.next_observations, next_obs),
            ):
                np.testing.assert_array_equal(stored[indexes, 0], expected)
            row["replay_occupancy"] = buf.size()
            # A fixed stride of actual training observations. This independent Monte Carlo
            # entropy probe restores the complete CPU Torch RNG state before learning resumes.
            sample = torch.as_tensor(buf.observations[indexes[::16], 0], device="cpu")
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                torch.random.default_generator.manual_seed(64901)
                action, logp = self.model.actor.action_log_prob(sample)
                q1, q2 = self.model.critic(sample, action)
                row.update(
                    sampled_entropy=float(-logp.mean()),
                    target_entropy=self.model.target_entropy,
                    log_alpha=float(self.model.log_ent_coef.detach().item()),
                    q1_mean=float(q1.mean()),
                    q2_mean=float(q2.mean()),
                    critic_disagreement=float((q1 - q2).abs().mean()),
                )
        self.intervals.append(row)
        self.block.clear()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run_diagnostics(root):
    root = Path(root).resolve()
    plan_path = root / "configs/m2_diagnostics.json"
    plan = json.loads(plan_path.read_text())
    base_path = root / plan["base_config"]
    base = json.loads(base_path.read_text())
    historical = json.loads((root / "results/m2_readiness.json").read_text())
    assert digest(base_path) == historical["config_sha256"]
    parent = root / "artifacts" / plan["config_id"]
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="training-", dir=parent))
    print(directory, flush=True)
    manifest = dict(
        plan=plan,
        base_config_sha256=digest(base_path),
        plan_sha256=digest(plan_path),
        source_sha256={
            p.name: digest(p)
            for p in (Path(__file__), Path(__file__).with_name("training.py"))
        },
        artifact_directory=str(directory.relative_to(root)),
        runs=[],
    )
    torch.set_num_threads(base["torch_threads"])
    pitch = PitchConfig(**base["pitch"])
    rates = {
        r["algorithm"]: [r["curve"][-1]["development"]["all"]["prevention"]]
        for r in historical["runs"]
        if r["stage"] == "pilot"
    }
    with gzip.open(directory / "m2_diagnostic_episodes.csv.gz", "xt", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "bank",
                "transitions",
                "scenario_id",
                "opponent_id",
                "steps",
                "outcome",
                "base_reward",
                "shot",
            ],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for stage, pairs in (
            ("repeat", plan["repeat_seeds"]),
            ("extended", [plan["extended_seed"]]),
        ):
            if stage == "extended":
                manifest["three_seed_medians"] = {
                    a: float(np.median(v)) for a, v in rates.items()
                }
                if (
                    min(manifest["three_seed_medians"].values())
                    >= plan["trigger_median_below"]
                ):
                    break
            for seed, stream in pairs:
                settings = dict(
                    base,
                    config_id=plan["config_id"],
                    policy_seed=seed,
                    scenario_stream_seed=stream,
                    repeat_steps=base["pilot_steps"],
                    extended_steps=plan["extended_steps"],
                )
                for algo in ALGORITHMS:
                    trace = BufferAudit()
                    result, rows = train_run(
                        settings, pitch, algo, stage, directory, trace=trace
                    )
                    assert all(window["timeouts"] == 0 for window in trace.intervals)
                    writer.writerows(rows)
                    f.flush()
                    result.update(
                        policy_seed=seed,
                        scenario_stream_seed=stream,
                        buffer_audit=trace.intervals,
                        training=summarize(trace.episodes),
                    )
                    manifest["runs"].append(result)
                    prevention = result["curve"][-1]["development"]["all"]["prevention"]
                    if stage == "repeat":
                        rates[algo].append(prevention)
                    print(
                        result["run_id"],
                        prevention,
                        result["training"]["interceptions"],
                        flush=True,
                    )
                    (directory / "m2_diagnostic_runs.json").write_text(
                        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
                    )
    manifest["episodes_sha256"] = digest(directory / "m2_diagnostic_episodes.csv.gz")
    (directory / "m2_diagnostic_runs.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return directory


if __name__ == "__main__":
    run_diagnostics(Path.cwd())
