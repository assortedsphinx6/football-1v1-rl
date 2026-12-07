"""Cross-adapter fixtures. All physical state is manufactured; no learner is fitted."""

from dataclasses import asdict, replace
import json
import numpy as np
import pytest

from football_rl.env import Scenario
from football_rl.research.final_contract import Episode
from football_rl.research.final_join import fixture_run, usage_readback
from football_rl.research.protocol import digest


def ep(n=0):
    return Episode(
        "v2", "fixed_actual", 7, n, digest(b"fixture-shot"), digest(b"fixture-policy")
    )


def counted(tmp_path, registered, supplied=None):
    values = list(registered)
    limits = dict(attempted_resets=3, train_steps=3, completed_episodes=3)
    run = fixture_run(tmp_path / "run", "a", limits)
    factory = run.final_factory("a", version="v2", assignments=values, phase="train")
    driver = iter(values if supplied is None else supplied)
    return run, factory("v2", assignment=driver.__next__)


@pytest.fixture
def overlap(monkeypatch):
    # Identical start at native keeper center. First submitted action terminates
    # on pre-existing contact; automatic reset repeats the ID with a fresh stream.
    monkeypatch.setattr(
        Scenario,
        "from_id",
        classmethod(
            lambda cls, sid, c: cls(
                c.keeper_start[0], c.keeper_start[1], 5.0, 20.0, 8.0, 0.0
            )
        ),
    )


def test_actual_counted_auto_reset(tmp_path, overlap):
    from football_rl.research.final_online import training_vec_env

    run, env = counted(tmp_path, [ep(), ep(1)])
    vec = training_vec_env(env)
    try:
        vec.reset()
        first = vec.reset_infos[0]["final_reset"]
        _, _, done, infos = vec.step(np.zeros((1, 2), np.float32))
        assert done.tolist() == [True]
        terminal = infos[0]["final_terminal"]
        assert (
            terminal["raw_prefix"]["reset"] == first
            and terminal["raw_prefix"]["shot_draws"] == 0
        )
        assert first["episode"] == asdict(ep()) and "terminal_observation" in infos[0]
        second = vec.reset_infos[0]["final_reset"]
        assert (
            first["shot_key"] != second["shot_key"]
            and first["scenario"] == second["scenario"]
        )
        assert second["episode"] == asdict(ep(1))
        attempts, completed, pending = usage_readback(run.journal.read_bytes())
        assert (
            pending is None
            and completed == attempts
            and completed["a"]
            == dict(attempted_resets=2, train_steps=1, completed_episodes=1)
        )
    finally:
        vec.close()


def test_native_reset_failure_retains_attempt(tmp_path, overlap):
    run, env = counted(tmp_path, [ep()])
    with pytest.raises(ValueError, match="scenario_id"):
        env.reset(options={"scenario_id": 8})
    attempts, completed, pending = usage_readback(run.journal.read_bytes())
    assert run.failed and pending["counts"] == {"attempted_resets": 1}
    assert attempts["a"]["attempted_resets"] == 1 and not completed
    events = [
        json.loads(line)
        for line in next(run.outputs.glob("final-events-*")).read_bytes().splitlines()
    ]
    assert [e["event"] for e in events] == ["assigned", "failed"]
    with pytest.raises(ValueError):
        env.reset()
    assert usage_readback(run.journal.read_bytes()) == (attempts, completed, pending)


def test_driver_cannot_replace_private_assignment(tmp_path, overlap):
    run, env = counted(tmp_path, [ep()], [replace(ep(), occurrence=1)])
    with pytest.raises(ValueError, match="Driver assignment"):
        env.reset()
    assert run.failed and not any(run.actual.values())


def test_combined_estimand_on_both_deployments():
    from football_rl.research.final_assessment import CONTRASTS

    for version in ("v1", "v2"):
        assert CONTRASTS[f"D-A_on_{version}"] == [(1, "D", version), (-1, "A", version)]
    assert CONTRASTS["primary"] == [(1, "D", "v2"), (-1, "C", "v2")]


@pytest.mark.parametrize("early_contact", [False, True])
def test_raw_native_hybrid_reuse(tmp_path, monkeypatch, early_contact):
    """R3 actual factory → R4 public phase controller → R7 raw evidence readback."""
    from football_rl.research.final_controllers import fixed, hybrid, terminal_witness
    from football_rl.research.final_contract import Artifact, Assessment
    from football_rl.research.final_assessment import assignment, _public_episode
    from football_rl.research.final_readback import verify_hybrid
    from football_rl.research.protocol import canonical

    def scenario(cls, sid, cfg):
        x, y = cfg.keeper_start if early_contact else (cfg.length - 8, 1)
        return cls(x, y, 5.0, 20.0, 8.0, 0.2)

    monkeypatch.setattr(Scenario, "from_id", classmethod(scenario))
    key = Assessment("hybrid", "sac.0.D", 102400, "v2", "iid", 0)
    binding = {
        "panels": {"iid": [7]},
        "streams": {
            "iid": {
                "episode_shot": ep().shot_domain,
                "policy_action": ep().policy_domain,
            }
        },
    }
    episode = assignment(key, binding)
    pair = {"case": asdict(key)}
    panel = {}
    for role, case in (("ll", replace(key, stage="endpoint")), ("la", key)):
        run = fixture_run(
            tmp_path / role,
            role,
            dict(attempted_resets=1, assessment_steps=160, completed_episodes=1),
        )
        factory = run.final_factory(
            role, version="v2", assignments=[episode], phase="assessment"
        )
        env = factory("v2", assignment=iter([episode]).__next__)
        still = fixed("stationary", policy_key=episode.key("policy_action"))
        rush = fixed("rush", policy_key=episode.key("policy_action"))
        policy = still if role == "ll" else hybrid(still, rush)
        try:
            steps, score, term, trunc, info = _public_episode(
                env, policy, reset_seed=7, physical_id=7
            )
        finally:
            env.close()
        outcome, prefix, flight = terminal_witness(info, term, trunc)
        assert flight is not early_contact
        panel[case] = dict(
            outcome=outcome,
            possession_prefix=prefix,
            observed_flight=flight,
            steps=steps,
            sparse_return=score,
            terminated=bool(term),
            truncated=bool(trunc),
        )
        raw = canonical(dict(case=asdict(case), info=info))
        path = tmp_path / (role + ".json")
        path.write_bytes(raw)
        pair[role] = asdict(Artifact(path.name, digest(raw)))
    verify_hybrid(panel, binding, [pair], tmp_path)
    # Even coordinated tampering of the reported digest and both witnesses still
    # fails native readback when the shot or release path disagrees with raw state.
    for role, case in (("ll", replace(key, stage="endpoint")), ("la", key)):
        path = tmp_path / pair[role]["path"]
        source = json.loads(path.read_bytes())
        terminal = source["info"]["final_terminal"]
        terminal["raw_prefix"]["shot_draws"] += 1
        terminal["possession_prefix"] = digest(canonical(terminal["raw_prefix"]))
        panel[case]["possession_prefix"] = terminal["possession_prefix"]
        raw = canonical(source)
        path.write_bytes(raw)
        pair[role]["sha256"] = digest(raw)
    with pytest.raises(ValueError):
        verify_hybrid(panel, binding, [pair], tmp_path)
