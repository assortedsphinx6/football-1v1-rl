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
    from football_rl.research.final_controllers import fixed, terminal_witness
    from football_rl.research.final_contract import Assessment
    from football_rl.research.final_assessment import assignment, _record_assignment
    from football_rl.research.final_readback import retain_terminal, verify_hybrid
    from football_rl.research.protocol import canonical

    def scenario(cls, sid, cfg):
        x, y = cfg.keeper_start if early_contact else (cfg.length - 8, 1)
        return cls(x, y, 5.0, 20.0, 8.0, 0.2)

    monkeypatch.setattr(Scenario, "from_id", classmethod(scenario))
    key = Assessment("hybrid", "sac.0.D", 102400, "v2", "iid", 0)
    binding = {
        "panels": {"iid": [7]},
        "policies": {"sac.0.D@102400": digest(b"fixture-policy")},
        "environments": {"v2": digest(b"fixture-env")},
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

        def retain(case, info):
            ref = retain_terminal(tmp_path, case, info)
            pair[role] = asdict(ref)
            with pytest.raises(FileExistsError):
                retain_terminal(tmp_path, case, info)

        try:
            panel[case] = _record_assignment(
                case,
                binding,
                env,
                still,
                rush=rush,
                terminal_witness=terminal_witness,
                retain=retain,
            )
        finally:
            env.close()
        assert panel[case]["observed_flight"] is not early_contact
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


@pytest.mark.parametrize(
    "version,opponent", [("v1", "direct"), ("v2", "pressure_actual")]
)
def test_collector_uses_one_counted_union_cursor(tmp_path, overlap, version, opponent):
    from football_rl.research.final_data import _record_episode, CONTROLLERS
    from football_rl.research.final_controllers import classify, fixed
    from football_rl.research.protocol import canonical

    episodes = [
        replace(ep(i), version=version, opponent=opponent)
        for i in range(len(CONTROLLERS))
    ]
    limits = dict(attempted_resets=4, collection_steps=4, completed_episodes=4)
    run = fixture_run(tmp_path / "claim", "union", limits)
    factory = run.final_factory(
        "union", version=version, assignments=episodes, phase="collection"
    )
    env = factory(version, assignment=iter(episodes).__next__)
    try:
        physical = Scenario.from_id(7, env.unwrapped.config)
        seal = digest(canonical({k: float(v) for k, v in vars(physical).items()}))
        for i, (episode, name) in enumerate(zip(episodes, CONTROLLERS, strict=True)):
            rows, witness = _record_episode(
                env,
                dict(episode=asdict(episode), reset_seal=seal),
                fixed(name, policy_key=episode.key("policy_action")),
                classify,
                i,
            )
            assert len(rows) == 1 and rows[0]["terminated"]
            assert witness["native_outcome"] == "interception"
        assert run.per_cell["union"] == limits
    finally:
        env.close()
    with pytest.raises(ValueError):
        factory(version, assignment=iter(episodes).__next__)


def test_per_cell_census_retains_interrupted_work(tmp_path):
    from football_rl.research.final_readback import read_attempt_history
    from football_rl.research.protocol import canonical

    def put(name, value):
        raw = value if isinstance(value, bytes) else canonical(value)
        (tmp_path / name).write_bytes(raw)
        return {"path": name, "sha256": digest(raw)}

    op = dict(cell="a", counts={"train_steps": 1})
    journal = put("usage.jsonl", canonical(dict(event="begin", **op)) + b'\n{"partial"')
    stopped = put(
        "a.json",
        dict(
            claim_id="one",
            cell="a",
            status="stopped",
            failure="worker exited",
            retained={"partial": journal},
            journal=journal,
            receipt=None,
        ),
    )
    failed = put(
        "b.json",
        dict(
            claim_id="one",
            cell="b",
            status="failed",
            failure="never entered",
            retained={},
            journal=None,
            receipt=None,
        ),
    )

    def census(claims):
        return put(
            "index", dict(schema="football-final-attempt-census/v1", claims=claims)
        )

    records = read_attempt_history(tmp_path, census([stopped, failed]))
    assert records["one", "a"]["incomplete_journal_tail"] == {
        "bytes": 10,
        "sha256": digest(b'{"partial"'),
    }
    assert records["one", "a"]["attempted"] == {"train_steps": 1}
    assert (
        records["one", "a"]["completed"] == {} and records["one", "a"]["pending"] == op
    )
    assert (
        records["one", "b"]["attempted"] == {}
        and records["one", "b"]["failure"] == "never entered"
    )
    from pathlib import Path
    from football_rl.research.final_contract import Artifact
    from football_rl.research.final_readback import CustodyRoots, read_integrated

    root = Path(__file__).resolve().parents[1]
    design = json.loads((root / "configs/final_integration_v1.json").read_bytes())
    index = put(
        "matrix",
        dict(
            schema="football-final-integrated-readback/v1",
            attempt_census=census([stopped, failed]),
        ),
    )
    roots = CustodyRoots(tmp_path, tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="unsuccessful"):
        read_integrated(design, Artifact(**index), roots=roots, repository=root)
    with pytest.raises(ValueError, match="accepted F1A"):
        read_integrated(
            dict(design, offline_batches=2),
            Artifact(**index),
            roots=roots,
            repository=root,
        )
    with pytest.raises(ValueError, match="duplicated"):
        read_attempt_history(tmp_path, census([stopped, stopped]))


def test_historical_loaders_with_r4_policy(tmp_path):
    import os
    from pathlib import Path
    from football_rl.research.final_controllers import fixed, hybrid
    from football_rl.research.final_readback import CustodyRoots
    from football_rl.research.final_contract import Artifact
    from football_rl.research.benchmark import original_checkpoints

    if not os.environ.get("F1_M3_CUSTODY_ROOT"):
        pytest.skip("Supply F1_M3_CUSTODY_ROOT for the six historical M3 checkpoints")
    repo = Path(__file__).resolve().parents[1]
    roots = CustodyRoots(Path(os.environ["F1_M3_CUSTODY_ROOT"]), repo, repo, tmp_path)
    rush = fixed("rush", policy_key=ep().key("policy_action"))
    observations = np.zeros((2, 14), dtype=np.float32)
    observations[1, 12] = 1
    for (algorithm, seed), sha in original_checkpoints(repo).items():
        name = f"{algorithm}-s{seed}"
        path = (
            f"artifacts/m3-official-v1/official-01/{name}/m3-official-v1-{algorithm}-official-s{seed}.zip"
            if algorithm in ("ppo", "sac")
            else f"results/m4_fits/{name}/checkpoint.pt"
        )
        policy = roots.load(Artifact(path, sha), algorithm=algorithm, device="cpu")
        mixed = hybrid(policy, rush)
        for control, obs in zip((policy, rush), observations, strict=True):
            expected = control(obs)
            assert (
                expected.shape == (2,)
                and expected.dtype == np.float32
                and np.all(np.abs(expected) <= 1)
            )
            np.testing.assert_array_equal(mixed(obs), expected)
        with pytest.raises(ValueError):
            roots.load(Artifact(path, "0" * 64), algorithm=algorithm, device="cpu")


@pytest.mark.parametrize(
    "version,sha",
    [
        ("v1", "f64ec793b456b94cea2fcffb290bd5813a4124a4ea6694a940898e4f405bc3d8"),
        ("v2", "d7f7584f3f5b8829fd30ac2bd3fa26be6387f9247793ea830de739566c45d7bc"),
    ],
)
def test_online_prefit_consumes_saved_whole_training_view(version, sha):
    import os
    from pathlib import Path
    from football_rl.offline_data import array_hash
    from football_rl.research.final_contract import Artifact
    from football_rl.research.final_online import _rows

    if not os.environ.get("F1_R5_MANUFACTURED_ROOT"):
        pytest.skip("Supply the retained R5 four-view fixture root")
    root = Path(os.environ["F1_R5_MANUFACTURED_ROOT"])
    ref = Artifact(f"views/{version}/improved/view.json", sha)
    view = json.loads(ref.verified_path(root).read_bytes())
    train = _rows(ref, version, root)
    assert array_hash(train) == view["splits"]["train"]["expanded_sha256"]
    assert len(train["obs"]) == view["splits"]["train"]["rows"]
    assert len(set(train["episode"])) == 1200
    with pytest.raises(ValueError):
        _rows(ref, "v1" if version == "v2" else "v2", root)


@pytest.mark.parametrize(
    "case",
    (
        "test_public_fit_loader_and_che0",
        "test_public_fit_loader_and_che1",
        "test_failures_preserve_partial0",
        "test_failed_automatic_reset_is0",
        "bc.0.A",
        "iql.0.D",
        "demo-v1",
        "demo-v2",
    ),
)
def test_independent_replay_of_saved_adapters(case, monkeypatch):
    import os
    from pathlib import Path
    from results.final_readiness.resources import verify_receipt
    from football_rl.research.final_contract import Artifact
    from football_rl.research.final_readback import verify_fit
    from football_rl.research.final_online import read_online_fit

    if not os.environ.get("F1_FIXTURE_CUSTODY_ROOT"):
        pytest.skip("Supply the retained R6 native fixture custody directory")
    repo = Path(__file__).resolve().parents[1]
    entries = json.loads(
        (repo / "results/final_readiness/producer-readbacks.json").read_bytes()
    )
    entry = entries[case]
    root = Path(os.environ["F1_FIXTURE_CUSTODY_ROOT"]) / entry["local_root"]
    cell = json.loads(Artifact(**entry["receipt"]).verified_path(root).read_bytes())[
        "cell"
    ]
    monkeypatch.setenv("F1_CUSTODY_ROOT", str(root))
    monkeypatch.setenv("F1_SUPERVISOR_PATH", entry["supervisor"]["path"])
    monkeypatch.setenv("F1_SUPERVISOR_SHA256", entry["supervisor"]["sha256"])
    result = verify_receipt(
        Artifact(**entry["receipt"]), Artifact(**entry["registration"])
    )
    assert asdict(result) == entry["qa"]
    qa = json.loads(result.verified_path(root).read_bytes())
    assert qa["status"] == entry["status"]
    if cell.startswith(("sac", "ppo")):
        reviewed = read_online_fit(
            Artifact(**entry["receipt"]), output_root=str(root), manufactured=True
        )
        assert reviewed["counts"] == qa["actual"] and reviewed["status"] == qa["status"]
    if cell.startswith("demo"):
        assert (
            qa["actual"]["collection_steps"] > 0 and qa["actual"]["offline_rows"] == 0
        )
        return
    design = json.loads((repo / "configs/final_integration_v1.json").read_bytes())
    if qa["status"] == "failed":
        assert qa["failure"]
        attempts, finished, pending = usage_readback(
            Artifact(**entry["original_usage"]).verified_path(root).read_bytes()
        )
        assert attempts[cell]["attempted_resets"] == 2
        if case == "test_failed_automatic_reset_is0":
            assert pending["counts"] == {"attempted_resets": 1}
            assert (
                finished[cell]["attempted_resets"] == 1
                and finished[cell]["train_steps"] == 9
            )
        else:
            assert pending is None and finished[cell]["train_steps"] == 11
        with pytest.raises(ValueError, match="completed independent"):
            verify_fit(design, cell, entry, {}, root)
        return
    # Prespecified reduced fixture doses. A toy receipt cannot satisfy the F1A dose.
    native = json.loads(Artifact(**entry["receipt"]).verified_path(root).read_bytes())
    online = cell.startswith(("sac", "ppo"))
    if online:
        dose = {"sac.0.D": 516, "ppo.0.A": 2048}[cell]
        checkpoints = {
            f"{cell}@{k}": v["sha256"] for k, v in reviewed["checkpoints"].items()
        }
    else:
        dose = 2
        checkpoints = {f"{cell}@{dose}": native["outputs"]["checkpoint"]["sha256"]}
    binding = {"policies": checkpoints}
    with pytest.raises(ValueError):
        verify_fit(design, cell, entry, binding, root)
    fixture_design = dict(
        design,
        online_transitions_per_fit=dose,
        offline_batches=dose,
        online_diagnostics=list(reviewed["checkpoints"]) if online else [],
    )
    actual = verify_fit(fixture_design, cell, entry, binding, root)
    assert actual == qa["actual"]
    bad = dict(checkpoints)
    bad[next(iter(checkpoints))] = "0" * 64
    with pytest.raises(ValueError, match="Evaluated snapshot"):
        verify_fit(fixture_design, cell, entry, {"policies": bad}, root)


def test_reconstruct_two_versions_four_views():
    import os
    from pathlib import Path
    from football_rl.research.final_readback import read_frozen_views

    if not os.environ.get("F1_R5_MANUFACTURED_ROOT"):
        pytest.skip("Supply the saved four-view fixture")
    root = Path(os.environ["F1_R5_MANUFACTURED_ROOT"])
    ids = {
        "v1": (
            "fedf592f6840ec06b85d8dd1c0182a56d485c49bcb5303b3261f1e41e00c56f8",
            "f64ec793b456b94cea2fcffb290bd5813a4124a4ea6694a940898e4f405bc3d8",
        ),
        "v2": (
            "62c6b5df48d2629e4fb476f2780824da33425039c42806b5a52cce703d188440",
            "d7f7584f3f5b8829fd30ac2bd3fa26be6387f9247793ea830de739566c45d7bc",
        ),
    }
    refs = {
        v: {
            r: dict(path=f"views/{v}/{r}/view.json", sha256=h)
            for r, h in zip(("original", "improved"), pair, strict=True)
        }
        for v, pair in ids.items()
    }
    read_frozen_views(refs, root)
