"""Fixed tensors and a disposable mechanical R7 branch. Never evaluates a scientific start."""

from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from policies import HERE, action, endpoint_panel, prefit_panel, torch, np
from ranking import prefix, witness, suffix, make_plan
from football_rl.research.lifecycle import Execution
from football_rl.research.protocol import Plan, canonical, digest


@torch.inference_mode()
def test_native_density_and_action():
    cfg = json.loads((HERE / "r2-prefit.json").read_bytes())
    panels = list(prefit_panel(cfg).values()) + [
        m.actor
        for m in endpoint_panel(
            json.loads((HERE / "joint-ranking.json").read_bytes())
        ).values()
    ]
    obs = np.linspace(-0.3, 0.6, 14, dtype=np.float32)
    for actor in panels:
        np.testing.assert_array_equal(
            action(actor, obs)[0], actor.predict(obs, deterministic=True)[0]
        )
        torch.manual_seed(314)
        native = actor.predict(obs, deterministic=False)[0]
        torch.manual_seed(314)
        z = torch.randn((1, 2)).numpy()
        submitted, lp = action(actor, obs, z, density=True)
        np.testing.assert_allclose(submitted, native, atol=2e-7, rtol=0)
        mu, l, _ = actor.get_action_dist_params(torch.tensor(obs[None]))
        dist = actor.action_dist.proba_distribution(mu, l)
        latent = mu + l.exp() * torch.tensor(z)
        expected = (
            dist.distribution.log_prob(latent).sum()
            - torch.log(1 - latent.tanh().square() + 1e-6).sum()
        )
        assert abs(lp - expected.item()) < 3e-6


def test_branch_and_discount(tmp_path):
    cfg = json.loads((HERE / "joint-ranking.json").read_bytes())
    raw = make_plan(cfg).spec
    raw["kind"] = "fixture"
    raw["allocations"]["prefix"] = {"start": 29, "stop": 30, "phase": "fixture"}
    for lim in [raw["limits"], *(cell["limits"] for cell in raw["cells"].values())]:
        for a, b in (
            ("eval_resets", "fixture_resets"),
            ("eval_steps", "fixture_steps"),
        ):
            lim[b], lim[a] = lim[a], 0
    r = Execution(Plan.from_dict(raw), tmp_path)
    origin = r.environment("direct-prefix", "prefix")
    dest = r.environment("direct-0", "prefix")
    token, obs, row = prefix(origin, 29, 0, 37, "possession")
    got, _ = dest.restore(token)
    assert (
        np.array_equal(got, obs)
        and digest(canonical(witness(dest))) == row["state_sha256"]
    )
    for a in row["commands"]:
        assert len(a) == 2

    class Dummy:
        gamma = 0.5
        log_ent_coef = torch.tensor(0.0)

    class One:
        def step(self, cmd):
            return obs, 1.0, True, False, {"outcome": "save"}

    assert suffix(One(), [0, 0], Dummy(), None)["soft"] == 1.0


def test_entropy_begins_after_fixed_command():
    from unittest.mock import patch

    class Model:
        gamma = 0.5
        actor = object()
        log_ent_coef = torch.tensor(np.log(0.25))

    class Two:
        step_index = 0

        def step(self, cmd):
            self.step_index += 1
            done = self.step_index == 2
            return (
                np.zeros(14, np.float32),
                float(done),
                done,
                False,
                {"outcome": "save"},
            )

    with patch("ranking.action", return_value=(np.zeros(2), -2.0)) as sampler:
        result = suffix(Two(), np.zeros(2), Model(), np.zeros((2, 2)))
    assert result["hard"] == 0.5 and result["soft"] == 0.75 and sampler.call_count == 1
