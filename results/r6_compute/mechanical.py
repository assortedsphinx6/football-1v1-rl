"""Zero-scenario checks on the real local backends. No learning or optimizer step."""

from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import os
from unittest.mock import patch

import numpy as np
import torch
from football_rl.official import MODELS, TransformedPolicy, checked_config
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv, Scenario
from pilot import ROOT, PilotEnv, bounded_batch, verify_recipe
from football_rl.training import load_checkpoint
from football_rl.official import learner_state


def forbidden(*args, **kwargs):
    raise AssertionError("unexpected simulator or optimizer call")


def check(device):
    cfg = checked_config(ROOT)
    with ExitStack() as traps:
        traps.enter_context(patch.object(FootballEnv, "reset", forbidden))
        traps.enter_context(patch.object(FootballEnv, "step", forbidden))
        traps.enter_context(patch.object(Scenario, "from_id", forbidden))
        traps.enter_context(patch.object(torch.optim.Adam, "step", forbidden))
        for method, cls in MODELS.items():
            m = cls(
                TransformedPolicy if method == "ppo" else "MlpPolicy",
                FootballEnv(PitchConfig()),
                device=device,
                seed=17,
                **cfg[method],
            )
            obs = torch.linspace(-1.0, 1.0, 14 * 8, device=device).reshape(8, 14)
            if method == "ppo":
                a, v, lp = m.policy(obs)
                v, lp, ent = m.policy.evaluate_actions(
                    obs, torch.cat([a, m.policy.rollout_latent], dim=1)
                )
                loss = v.mean() + lp.mean() + ent.mean()
            else:
                a, lp = m.actor.action_log_prob(obs)
                q = m.critic(obs, a)
                loss = q[0].mean() + q[1].mean() + lp.mean()
            loss.backward()
            assert (
                m.num_timesteps == 0
                and torch.isfinite(loss)
                and all(
                    torch.isfinite(p.grad).all()
                    for p in m.policy.parameters()
                    if p.grad is not None
                )
            )
            with TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / "mechanical.zip"
                m.save(checkpoint)
                reload = load_checkpoint(cls, checkpoint, device)
                verify_recipe(
                    reload, cfg, method, dict(steps=0, policy_seed=17), device
                )
                assert learner_state(reload) == learner_state(m)
                panel = obs.detach().cpu().numpy()
                np.testing.assert_array_equal(
                    bounded_batch(m, panel), bounded_batch(reload, panel)
                )
            m.get_env().close()
    return "forward/backward, recipe and save/reload passed; zero resets, steps, Adam calls"


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
    # Verify that invalid requests fail before the underlying physics is reached.
    with (
        patch.object(FootballEnv, "reset", forbidden),
        patch.object(FootballEnv, "step", forbidden),
    ):
        for f in [
            lambda: PilotEnv(PitchConfig(), range(100, 102), 1).reset(
                options={"scenario_id": 99}
            ),
            lambda: PilotEnv(PitchConfig(), range(100, 102), 0).step([0, 0]),
        ]:
            try:
                f()
            except ValueError:
                pass
            else:
                raise AssertionError("budget or allow-list bypass")
    results = {}
    for dev in ("cpu", "mps"):
        try:
            results[dev] = check(dev)
        except (RuntimeError, NotImplementedError, TypeError) as e:
            results[dev] = f"{type(e).__name__}: {e}"
    print(json.dumps(results, indent=2))
