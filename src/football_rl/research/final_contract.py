"""F1A shared adapter types and symbolic plans. No production allocation or imports of drivers."""

from collections import Counter
from dataclasses import asdict, dataclass
import re
from itertools import product
from pathlib import PurePosixPath, PureWindowsPath
from typing import Callable, Iterator, Literal, Protocol, TYPE_CHECKING

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from .lifecycle import Execution

from .benchmark import sha
from .protocol import canonical, digest, fields, file_digest, integer, safe_path

Version = Literal["v1", "v2"]
Split = Literal["train", "validation"]
Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Artifact:
    """Path relative to a verified custody root, with raw file SHA-256."""

    path: str
    sha256: str

    def __post_init__(self):
        path = PurePosixPath(self.path)
        if (
            path.is_absolute()
            or PureWindowsPath(self.path).drive
            or "\\" in self.path
            or not path.parts
            or ".." in path.parts
            or str(path) != self.path
        ):
            raise ValueError("Expected a canonical relative artifact path")
        sha(self.sha256)

    def verified_path(self, root):
        path = safe_path(root, self.path)
        if file_digest(path) != self.sha256:
            raise ValueError("Artifact differs from its custody pin")
        return path


@dataclass(frozen=True)
class Episode:
    """Assigned privately by a future registry. Ordinal counts resets, including repeats."""

    version: Version
    opponent: str
    physical_id: int
    occurrence: int
    shot_domain: str
    policy_domain: str

    def __post_init__(self):
        allowed = {
            "v1": ("direct", "dribbling", "adaptive"),
            "v2": ("fixed_actual", "pressure_actual", "fixed_risk"),
        }
        if self.opponent not in allowed.get(self.version, ()):
            raise ValueError("Unsupported version/opponent")
        integer(self.physical_id)
        integer(self.occurrence)
        if sha(self.shot_domain) == sha(self.policy_domain):
            raise ValueError("Policy and shot domains must be distinct")

    def key(self, role):
        """A stream identity only. This function draws no variates."""
        domains = {
            "episode_shot": self.shot_domain,
            "policy_action": self.policy_domain,
        }
        return digest(
            canonical([role, domains[role], self.physical_id, self.occurrence])
        )


def training_assignments(version, registered_schedule, *, shot_domain, policy_domain):
    """Bind the attempted reset ordinal before the learner receives an observation."""
    for occurrence, (physical_id, opponent) in enumerate(registered_schedule):
        if opponent in ("fixed_risk", "adaptive"):
            raise ValueError("Held-out opponent in an online training schedule")
        yield Episode(
            version, opponent, physical_id, occurrence, shot_domain, policy_domain
        )


@dataclass(frozen=True)
class Fit:
    algorithm: str
    block: int
    condition: str
    environment_seal: Artifact
    rng_manifest: Artifact
    dataset_view: Artifact | None
    execution_plan: Artifact

    def __post_init__(self):
        online = self.algorithm in ("ppo", "sac")
        integer(self.block)
        if (
            self.condition not in ("A", "B", "C", "D")
            or self.algorithm not in ("ppo", "sac", "bc", "iql")
            or self.block >= (4 if online else 3)
        ):
            raise ValueError("Unknown factorial fit")
        needs_data = not online or self.condition in ("B", "D")
        if needs_data != (self.dataset_view is not None):
            raise ValueError("Dataset input does not match learning recipe")


class Factory(Protocol):
    def __call__(
        self, version: Version, *, assignment: Callable[[], Episode]
    ) -> gym.Env: ...


class Trainer(Protocol):
    def __call__(
        self, fit: Fit, *, factory: Factory | None, run: "Execution", output_root: str
    ) -> Artifact: ...


class Collector(Protocol):
    def __call__(
        self, plan: Artifact, *, factory: Factory, run: "Execution", output_root: str
    ) -> Artifact: ...


class ViewBuilder(Protocol):
    def __call__(
        self, collection: Artifact, assignment_manifest: Artifact, *, output_root: str
    ) -> tuple[Artifact, Artifact]: ...


class FixedPolicy(Protocol):
    def __call__(self, name: str, *, policy_key: str) -> Policy: ...


class ResourceVerifier(Protocol):
    def __call__(
        self, plan: Artifact, runtime: Artifact, *, checkout: str
    ) -> Artifact: ...


class Loader(Protocol):
    def __call__(self, actor: Artifact, *, algorithm: str, device: str) -> Policy: ...


@dataclass(frozen=True)
class ViewSlot:
    """Design positions only. Binding these to physical starts requires a separate seal."""

    stratum: int
    split: Split
    ordinal: int
    original: tuple[str, str]
    improved: tuple[str, str]


def dataset_slots(design) -> Iterator[ViewSlot]:
    pairs = design["original_pairs_per_opponent_train_validation"]
    for stratum in range(2):
        for i, split in enumerate(("train", "validation")):
            ordinal = 0
            for pair, counts in sorted(pairs.items()):
                for _ in range(counts[i]):
                    yield ViewSlot(
                        stratum,
                        split,
                        ordinal,
                        tuple(pair.split("/")),
                        tuple(design["improved_pair"]),
                    )
                    ordinal += 1


@dataclass(frozen=True)
class Assessment:
    stage: str
    actor: str
    checkpoint: int
    version: Version
    bank: str
    slot: int


def endpoints(design):
    """(Actor name, final dose, training version); historical seed labels match M3/M4."""
    for algo, blocks in design["blocks"].items():
        online = algo in ("ppo", "sac")
        dose = (
            design["online_transitions_per_fit"]
            if online
            else design["offline_batches"]
        )
        for block, (arm, (env, _)) in product(
            range(blocks), design["conditions"].items()
        ):
            yield f"{algo}.{block}.{arm}", dose, env
        for seed in range(3):
            yield f"historical.{algo}.{seed}", 0, "v1"
    for name in design["heuristics"]:
        yield f"heuristic.{name}", 0, None


def assessment_slots(design) -> Iterator[Assessment]:
    """Each slot is an ordinal within a sealed panel, never an empirical scenario ID."""
    sizes = design["panel_sizes"]
    for actor, dose, train in endpoints(design):
        for env, bank in product(design["versions"], ("iid", "held_out")):
            for slot in range(sizes[bank]):
                yield Assessment("endpoint", actor, dose, env, bank, slot)
        if actor.split(".")[0] in ("ppo", "sac"):
            for step, slot in product(
                design["online_diagnostics"], range(sizes["diagnostic"])
            ):
                yield Assessment("diagnostic", actor, step, train, "diagnostic", slot)
            for env, slot in product(
                design["versions"], range(sizes["hybrid_iid_subset"])
            ):
                yield Assessment("hybrid", actor, dose, env, "iid", slot)


def run_assessment(
    binding: Artifact, *, factory: Factory, run: "Execution", output_root: str
):
    """F1A has no empirical entry. Even a copied historical release cannot invoke a driver."""
    raise PermissionError(
        "F1A is a design contract. Assessment requires a separately released runner."
    )


def inventory(design, *, lost_demo_reuses=0, additional_ll_encounters=0):
    """Reprice missing reuse before requesting any allocation. No implied retry."""
    integer(lost_demo_reuses)
    integer(additional_ll_encounters)
    if design["status"] != "readiness-only" or design["allocations"]:
        raise ValueError("F1A cannot allocate production work")
    stages = Counter(case.stage for case in assessment_slots(design))
    slots = list(dataset_slots(design))
    versions = len(design["versions"])
    reused = versions * sum(len(set(s.original) & set(s.improved)) for s in slots)
    if lost_demo_reuses > reused or additional_ll_encounters > stages["hybrid"]:
        raise ValueError("Reuse delta exceeds planned opportunities")
    demos = (
        versions * sum(len(set(s.original + s.improved)) for s in slots)
        + lost_demo_reuses
    )
    online = sum(design["blocks"][a] for a in ("ppo", "sac")) * len(
        design["conditions"]
    )
    offline = sum(design["blocks"][a] for a in ("bc", "iql")) * len(
        design["conditions"]
    )
    assess = sum(stages.values()) + additional_ll_encounters
    horizon = design["max_steps_per_episode"]
    train = online * design["online_transitions_per_fit"]
    improved = sum(v[1] == "improved" for v in design["conditions"].values())
    prefit = sum(design["blocks"][a] for a in ("ppo", "sac")) * improved
    return dict(
        online_fits=online,
        offline_fits=offline,
        fresh_actors=online + offline,
        historical_actors=3 * len(design["blocks"]),
        heuristics=len(design["heuristics"]),
        endpoint_encounters=stages["endpoint"],
        diagnostic_encounters=stages["diagnostic"],
        hybrid_encounters=stages["hybrid"],
        assessment_encounters=assess,
        demo_episodes=demos,
        demo_steps_max=demos * horizon,
        assessment_steps_max=assess * horizon,
        online_steps=train,
        combined_steps_max=(demos + assess) * horizon + train,
        supervised_row_draws=prefit * design["prefit_batches"] * design["batch_size"],
        offline_row_draws=offline * design["offline_batches"] * design["batch_size"],
    )


@dataclass(frozen=True)
class CollectionIdentity:
    source: str
    environment: str
    controller: str
    episode: Episode
    reset_seal: str
    policy_rng: str

    def seal(self):
        if not re.fullmatch("[0-9a-f]{40}", self.source):
            raise ValueError("Expected a full source commit")
        for value in (
            self.environment,
            self.controller,
            self.reset_seal,
            self.policy_rng,
        ):
            sha(value)
        return digest(canonical(asdict(self)))


def check_prefit(algorithm, before, after, batches):
    """Compare sealed native prefit witnesses. Scale output can move through SAC features."""
    if algorithm not in ("ppo", "sac") or batches not in (0, 2000):
        raise ValueError("Unknown prefit treatment")
    fixed = ("critic", "native_optimizer", "native_rng", "scale_parameters")
    if algorithm == "sac":
        fixed += ("target_critic", "temperature", "replay")
    else:
        fixed += ("scale_outputs",)
    if not batches:
        fixed += ("actor_mean", "scale_outputs")
    for state in (before, after):
        for field in set(fixed) | {"actor_mean", "scale_outputs"}:
            sha(state[field])
    if any(before[k] != after[k] for k in fixed):
        raise ValueError("Prefit changed protected native state")
    if batches and before["actor_mean"] == after["actor_mean"]:
        raise ValueError("Prefit failed to change mean")
    if (
        after["supervised_updates"] != batches
        or after["supervised_rows"] != batches * 128
    ):
        raise ValueError("Prefit exposure differs from treatment")


def validate_coverage(coverage, split, gates, *, version, controllers):
    """Validate a frozen view's episode census as independently derived from raw rows."""

    index = ("train", "validation").index(split)
    fields(coverage, ("opponents", "interceptions"))
    integer(coverage["interceptions"])
    if (
        coverage["interceptions"]
        < gates["interceptions_pooled_train_validation"][index]
    ):
        raise ValueError("Insufficient interception coverage")
    if len(coverage["opponents"]) != 2 or version not in ("v1", "v2"):
        raise ValueError("Expected two registered opponents and a known version")
    for group in coverage["opponents"]:
        fields(group, ("positive", "negative", "active", "controllers"))
        for name in ("positive", "negative", "active"):
            integer(group[name])
        if (
            min(group["positive"], group["negative"])
            < gates["endings_per_sign_per_opponent_train_validation"][index]
        ):
            raise ValueError("Insufficient reward-sign coverage")
        if (
            version == "v2"
            and group["active"]
            < gates["proposed_v2_active_defenses_per_opponent_train_validation"][index]
        ):
            raise ValueError("Insufficient active-defense coverage")
        fields(group["controllers"], controllers)
        for cell in group["controllers"].values():
            fields(cell, ("episodes", "possession_rows", "flight_rows"))
            for n in cell.values():
                integer(n)
            if (
                cell["episodes"]
                < gates["episodes_per_controller_opponent_train_validation"][index]
                or min(cell["possession_rows"], cell["flight_rows"])
                < gates["rows_per_phase_per_controller_opponent_each_split"]
            ):
                raise ValueError("Insufficient controller support")


def check_resource_receipt(actual, limits, *, completed):
    """Counts are actual attempted work, retained on partial failure. Caller supplies sealed limits."""

    fields(actual, limits)
    for name, limit in limits.items():
        integer(limit)
        integer(actual[name])
        if actual[name] > limit:
            raise ValueError(f"Resource limit exceeded: {name}")
    if (
        completed
        and actual["attempted_resets"]
        != actual["completed_episodes"] + actual["open_training_episodes"]
    ):
        raise ValueError("Unreconciled completed reset census")
