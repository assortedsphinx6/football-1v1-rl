"""R7/v1 plan validation, explicit physical allocations and immutable JSON seals."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from .reservations import PROTECTED, RESERVED_SEEDS
from .variants import Variant

COUNTERS = (
    "fixture_resets",
    "fixture_steps",
    "train_resets",
    "train_steps",
    "eval_resets",
    "eval_steps",
    "collection_resets",
    "collection_steps",
    "actor_updates",
    "critic_updates",
    "temperature_updates",
    "value_updates",
    "supervised_updates",
    "supervised_rows",
    "replay_rows",
    "offline_rows",
)
PHASES = ("train", "eval", "collection", "fixture")


def scientific_scalar(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating) and value.dtype.itemsize <= 8:
        return float(value)
    raise TypeError(f"Unsupported scientific JSON value: {type(value).__name__}")


def canonical(obj):
    return json.dumps(
        obj,
        default=scientific_scalar,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
        return result.hexdigest()


def fields(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names):
        raise ValueError(f"Expected fields {sorted(names)}")


def integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"Expected an integer >= {minimum}")


def identifier(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,79}", s):
        raise ValueError(f"Invalid identifier {s!r}")


def safe_path(root, name):
    p = Path(name)
    if p.is_absolute() or not p.parts or ".." in p.parts or p.as_posix() != name:
        raise ValueError(f"Expected canonical relative path: {name}")
    root = Path(root).resolve()
    value = root.joinpath(p).resolve()
    if not value.is_relative_to(root):
        raise ValueError(f"Path outside root: {name}")
    return value


@dataclass(frozen=True)
class Plan:
    """Canonical bytes are the sole stored state. Decoding returns a fresh copy."""

    payload: bytes

    def __post_init__(self):
        spec = json.loads(self.payload)
        fields(
            spec,
            (
                "schema",
                "study",
                "kind",
                "source_commit",
                "inputs",
                "cells",
                "allocations",
                "streams",
                "limits",
                "wall_seconds",
                "min_free_bytes",
                "protocol",
            ),
        )
        if type(self.payload) is not bytes or self.payload != canonical(spec):
            raise ValueError("Noncanonical plan")
        if spec["schema"] != "football-research/v1" or spec["kind"] not in (
            "fixture",
            "study",
        ):
            raise ValueError("Unknown schema or execution kind")
        identifier(spec["study"])
        if not re.fullmatch(r"[0-9a-f]{40}", spec["source_commit"]):
            raise ValueError("Full source commit required")
        if spec["protocol"] not in spec["inputs"]:
            raise ValueError("Protocol must be a hashed input")
        for path, h in spec["inputs"].items():
            safe_path(Path.cwd(), path)
            if not re.fullmatch(r"[0-9a-f]{64}", h):
                raise ValueError("Expected SHA-256")
        allocations = spec["allocations"]
        spans = [*PROTECTED, *(range(x, x + 1) for x in RESERVED_SEEDS)]
        for name, allocation in allocations.items():
            identifier(name)
            fields(allocation, ("phase", "start", "stop"))
            lo, hi = allocation["start"], allocation["stop"]
            integer(lo)
            integer(hi, lo + 1)
            phase = allocation["phase"]
            if phase not in PHASES or (spec["kind"] == "fixture") != (
                phase == "fixture"
            ):
                raise ValueError("Allocation kind/phase mismatch")
            if any(max(lo, r.start) < min(hi, r.stop) for r in spans):
                raise ValueError("Allocation overlaps a protected or declared range")
            spans.append(range(lo, hi))
        streams = spec["streams"]
        for name, seed in streams.items():
            identifier(name)
            integer(seed)
            if any(seed in span for span in spans):
                raise ValueError("Seed collides with a physical namespace")
        if len(set(streams.values())) != len(streams):
            raise ValueError("Use a common stream name to express deliberate pairing")
        if not spec["cells"]:
            raise ValueError("Empty cell panel")
        used_allocations, used_streams = set(), set()
        counters = COUNTERS + (
            ("branch_restores",) if "branch_restores" in spec["limits"] else ()
        )
        for name, cell in spec["cells"].items():
            identifier(name)
            fields(cell, ("variant", "allocations", "streams", "limits"))
            variant_keys = ("name", "opponent", "arm", "sigma_degrees")
            if "aim_probabilities" in cell["variant"]:
                variant_keys += ("aim_probabilities",)
            fields(cell["variant"], variant_keys)
            fields(cell["limits"], counters)
            for maximum in cell["limits"].values():
                integer(maximum)
            variant = Variant(**cell["variant"])
            if variant.name == "composition-fixture-v1" and spec["kind"] != "fixture":
                raise ValueError("Combined steering and pressure are fixture-only")
            for names, registry, used in (
                (cell["allocations"], allocations, used_allocations),
                (cell["streams"], streams, used_streams),
            ):
                if (
                    not isinstance(names, list)
                    or len(names) != len(set(names))
                    or set(names) - registry.keys()
                ):
                    raise ValueError("Invalid cell allocation/stream references")
                used.update(names)
        if used_allocations != allocations.keys() or used_streams != streams.keys():
            raise ValueError("Unused allocation or seed stream")
        fields(spec["limits"], counters)
        for key, maximum in spec["limits"].items():
            integer(maximum)
            if maximum != sum(cell["limits"][key] for cell in spec["cells"].values()):
                raise ValueError("Cell budgets must reconcile to study totals")
        integer(spec["wall_seconds"], 1)
        integer(spec["min_free_bytes"])
        if spec["kind"] == "fixture" and any(
            n
            for k, n in spec["limits"].items()
            if not k.startswith("fixture_") and k != "branch_restores"
        ):
            raise ValueError("Synthetic fixtures have zero scientific debits")

    @classmethod
    def from_dict(cls, spec):
        return cls(canonical(spec))

    @property
    def spec(self):
        return json.loads(self.payload)

    @property
    def seal(self):
        return digest(self.payload)

    def rng(self, cell, stream, *keys):
        """New replayable PCG64 generator. Identical shared names and keys pair draws."""
        spec = self.spec
        if stream not in spec["cells"][cell]["streams"]:
            raise ValueError("Unassigned stream")
        for key in keys:
            integer(key)
        return np.random.Generator(np.random.PCG64([spec["streams"][stream], *keys]))
