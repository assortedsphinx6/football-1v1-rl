"""R7 integration boundary for the F1 adapters. No scheduler or launch entry point."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym

from .final_contract import Artifact, Episode
from .lifecycle import Execution
from .protocol import canonical, digest, integer


def fixture_run(folder, cell, limits):
    """An isolated manufactured Execution. Cannot issue an allocation or grant."""
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    for n in limits.values():
        integer(n)
    spec = dict(
        kind="fixture",
        cells={cell: {"limits": dict(limits)}},
        limits=dict(limits),
        wall_seconds=120,
        min_free_bytes=0,
    )
    return Execution(SimpleNamespace(spec=spec), folder)


def counted_factory(run, cell, *, factory, version, assignments, phase):
    """Bind the registered episode sequence independently of a learner's reset callback.

    One consumer owns the cursor. Beginning a reset spends its ordinal, even when
    a caller rejects the returned assignment or the native reset raises.
    """
    step_counter = {
        "train": "train_steps",
        "diagnostic": "diagnostic_steps",
        "collection": "collection_steps",
        "assessment": "assessment_steps",
    }[phase]
    expected = iter(assignments)
    built = False

    def build(requested_version, *, assignment):
        nonlocal built
        if built or version != requested_version:
            raise ValueError("Factory already consumed or version mismatch")
        built = True
        current = None
        calls = 0

        def take():
            nonlocal calls
            calls += 1
            if calls != 1 or current is None:
                raise ValueError("Assignment requested outside registered reset")
            supplied = assignment()
            if supplied != current:
                raise ValueError("Driver assignment differs from registered episode")
            return current

        class Counted(gym.Wrapper):
            active = False

            def reset(self, *, seed=None, options=None):
                nonlocal current, calls
                with run.debit(cell, attempted_resets=1):
                    if self.active:
                        raise ValueError("Reset would discard an unfinished episode")
                    current = next(expected, None)
                    calls = 0
                    try:
                        if (
                            not isinstance(current, Episode)
                            or current.version != version
                        ):
                            raise ValueError("Missing or invalid registered episode")
                        identity = digest(canonical(asdict(current)))
                        run.record(dict(event="assigned", cell=cell, episode=identity))
                        obs, info = self.env.reset(seed=seed, options=options)
                        witness = info["final_reset"]
                        if (
                            calls != 1
                            or witness["episode"] != asdict(current)
                            or witness["shot_key"] != current.key("episode_shot")
                            or witness["policy_key"] != current.key("policy_action")
                            or witness["scenario_sha256"]
                            != digest(canonical(witness["scenario"]))
                        ):
                            raise ValueError(
                                "Native reset witness differs from assignment"
                            )
                        self.active = True
                        return obs, info
                    finally:
                        current = None

            def step(self, action):
                with run.debit(cell, **{step_counter: 1}):
                    if not self.active:
                        raise ValueError("Step outside a successfully reset episode")
                    obs, reward, terminated, truncated, info = self.env.step(action)
                    if terminated and truncated:
                        raise ValueError("Ambiguous terminal flags")
                    if terminated or truncated:
                        self.active = False
                if terminated or truncated:
                    with run.debit(cell, completed_episodes=1):
                        run.record(
                            dict(event="terminal", cell=cell, outcome=info["outcome"])
                        )
                return obs, reward, terminated, truncated, info

        return Counted(factory(version, assignment=take))

    return build


def usage_readback(journal):
    """Reconcile begin/complete pairs; never infer completion of interrupted work."""
    attempted, completed, pending = {}, {}, None
    for line in journal.splitlines():
        event = json.loads(line)
        kind, cell = event["event"], event["cell"]
        if kind in ("assigned", "terminal"):
            if pending is None or pending["cell"] != cell:
                raise ValueError("Orphan native witness")
            continue
        counts = event["counts"]
        for n in counts.values():
            integer(n)
        if not counts:
            raise ValueError("Missing usage counters")
        if kind == "begin" and pending is None:
            pending = {k: v for k, v in event.items() if k != "event"}
            attempted.setdefault(cell, Counter()).update(counts)
        elif kind == "completed" and pending == {
            k: v for k, v in event.items() if k not in ("event", "seconds")
        }:
            completed.setdefault(cell, Counter()).update(counts)
            pending = None
        else:
            raise ValueError("Unmatched, nested or duplicated usage event")
    return attempted, completed, pending
