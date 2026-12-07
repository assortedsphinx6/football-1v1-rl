"""Coordinator readback of final native evidence. All external digests come from custody."""

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .benchmark import original_checkpoints
from .final_assessment import assignment, read_assessment
from .evidence import blob
from .final_contract import Artifact, Assessment, endpoints
from .final_join import usage_readback
from .lifecycle import write_new
from .protocol import canonical, digest, fields, integer


@dataclass(frozen=True)
class CustodyRoots:
    online: Path
    offline: Path
    heuristics: Path
    evidence: Path

    per_cell: Mapping[str, Path] = field(default_factory=dict)

    def __post_init__(self):
        def checked(root):
            root = Path(root)
            if not root.is_absolute() or not root.is_dir():
                raise ValueError("Missing explicit absolute custody root")
            return root.resolve(strict=True)

        for k in ("online", "offline", "heuristics", "evidence"):
            object.__setattr__(self, k, checked(getattr(self, k)))
        object.__setattr__(
            self,
            "per_cell",
            MappingProxyType({k: checked(v) for k, v in self.per_cell.items()}),
        )

    def native_root(self, cell):
        return self.per_cell.get(cell, self.evidence)

    def policy_root(self, actor):
        if actor.split("@")[0] in self.per_cell:
            return self.per_cell[actor.split("@")[0]]
        names = actor.split("@")[0].split(".")
        if names[0] == "heuristic":
            return self.heuristics
        algorithm = names[1] if names[0] == "historical" else names[0]
        if algorithm in ("bc", "iql"):
            return self.offline
        if algorithm in ("ppo", "sac"):
            return self.online
        raise ValueError("Unknown policy family")

    def load(self, ref, *, algorithm, device, actor=None):
        """Bind custody only for this load; return the downstream public policy."""
        if algorithm in ("ppo", "sac"):
            from .final_online import load_online, online_custody

            root, bind, loader = self.online, online_custody, load_online
        elif algorithm in ("bc", "iql"):
            from .final_offline import load_offline, custody

            root, bind, loader = self.offline, custody, load_offline
        else:
            raise ValueError("Unsupported learner")
        if actor is not None:
            parts = actor.split("@")[0].split(".")
            if algorithm != (parts[1] if parts[0] == "historical" else parts[0]):
                raise ValueError("Actor and loader algorithm differ")
            root = self.policy_root(actor)
        with bind(root):
            return loader(ref, algorithm=algorithm, device=device)


def read_bytes(root, spec):
    ref = Artifact(**spec)
    raw = ref.verified_path(root).read_bytes()
    if digest(raw) != ref.sha256:
        raise ValueError("Artifact changed during read")
    return raw


def read_json(root, spec):
    return json.loads(read_bytes(root, spec))


def retain_terminal(root, case, info):
    """Save one encounter exclusively. Its supervisor independently seals the returned ref."""
    root = Path(root)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Expected an existing absolute native-witness root")
    source = dict(case=asdict(case), info=info)
    name = "terminal-" + digest(canonical(source["case"])) + ".json"
    path = root / name
    write_new(path, source)
    return Artifact(name, digest(canonical(source)))


def verify_hybrid(panel, binding, cases, root):
    """Reconstruct each LL/LA pair from separately retained raw native terminal records."""
    from .final_controllers import terminal_witness, verify_prefix_pair

    expected = {key for key in panel if key.stage == "hybrid"}
    used = set()
    for entry in cases:

        hybrid = Assessment(**entry["case"])
        if hybrid not in expected:
            raise ValueError("Unexpected hybrid witness")
        expected.remove(hybrid)
        ll = replace(hybrid, stage="endpoint")
        traces = []
        for role, key in (("ll", ll), ("la", hybrid)):
            ref = entry[role]
            path = Artifact(**ref).verified_path(root)
            if path in used:
                raise ValueError("An encounter must have its own custody record")
            used.add(path)
            # Each artifact is a native terminal source with the assignment label
            # attached before publication. Independent index seals are outside the row ledger.
            source = read_json(root, ref)
            if source["case"] != asdict(key):
                raise ValueError("Native witness belongs to a different assignment")
            info = source["info"]
            row = panel[key]
            outcome, prefix, observed = terminal_witness(
                info, row["terminated"], row["truncated"]
            )
            trace = info["final_terminal"]
            if (
                outcome != row["outcome"]
                or prefix != row["possession_prefix"]
                or observed != row["observed_flight"]
                or trace["state"]["steps"] != row["steps"]
            ):
                raise ValueError("Native terminal record differs from ledger")
            traces.append(canonical(trace["raw_prefix"]))
        verify_prefix_pair(
            *traces,
            episode=assignment(hybrid, binding),
            ll_sha256=panel[ll]["possession_prefix"],
            la_sha256=panel[hybrid]["possession_prefix"],
        )
    if expected:
        raise ValueError("Missing raw evidence for LL reuse")


def read_frozen_views(refs, root):
    """Reconstruct every split and its coverage from the two authenticated raw unions."""
    from .final_data import read_view

    fields(refs, ("v1", "v2"))
    starts = None
    for version, pair in refs.items():
        fields(pair, ("original", "improved"))
        manifests = {}
        for recipe, ref in pair.items():
            view = Artifact(**ref)
            read_view(view, version=version, recipe=recipe, output_root=str(root))
            manifests[recipe] = read_json(root, ref)
        original, improved = (manifests[k] for k in ("original", "improved"))
        if (
            original["collection"] != improved["collection"]
            or original["assignment"] != improved["assignment"]
            or len(set(original["episodes"]) & set(improved["episodes"])) != 900
        ):
            raise ValueError(
                "Recipe views do not share the registered union and overlap"
            )
        assigned = read_json(root, original["assignment"])
        source = assigned["starts"]["sha256"]
        if starts is not None and starts != source:
            raise ValueError("Demo versions differ in physical starts or split")
        starts = source


def verify_fit(design, actor, refs, binding, root):
    """Require the independently pinned R6 readback, its exact native inputs and endpoint dose."""
    algorithm, block, condition = actor.split(".")
    online = algorithm in ("ppo", "sac")
    qa = read_json(root, refs["qa"])
    native = read_json(root, refs["receipt"])
    registration = read_json(root, refs["registration"])
    supervisor = read_json(root, refs["supervisor"])
    if (
        qa["schema"] != "football-f1-independent-receipt/v1"
        or qa["receipt"] != refs["receipt"]
        or qa["registration"] != refs["registration"]
        or qa["supervisor_sha256"] != refs["supervisor"]["sha256"]
        or supervisor["receipt_sha256"] != refs["receipt"]["sha256"]
        or native["registration_sha256"] != refs["registration"]["sha256"]
        or qa["actual"] != native["counts"]
        or qa["resources"] != native["resources"]
        or qa["status"] != "completed"
        or native["status"] != "completed"
        or supervisor["status"] != "completed"
        or native["cell"] != actor
    ):
        raise ValueError("Fit lacks completed independent native verification")
    cell = registration["cells"][actor]
    if (
        cell["format"] != "r7-native"
        or qa["native_initial"] is None
        or cell["block"] != int(block)
        or cell["algorithm"] != algorithm
        or cell["version"] != design["conditions"][condition][0]
        or cell["condition"] != condition
        or cell["stage"] != ("training" if online else "offline")
        or registration["source_commit"] != native["source_commit"]
        or cell["inputs"] != native["inputs"]
    ):
        raise ValueError("Fit identity differs from registered factorial cell")
    counts = qa["actual"]
    fields(counts, design["receipt_schema"]["counts"])
    for count in counts.values():
        integer(count)
    # Re-open every native input/output, even when a QA receipt is available.
    for group in ("inputs", "outputs"):
        for artifact in native[group].values():
            Artifact(**artifact).verified_path(root)
    dose = design["online_transitions_per_fit"] if online else design["offline_batches"]
    if (
        counts["train_steps"] != (dose if online else 0)
        or counts["supervised_updates"]
        != (design["prefit_batches"] if online and condition in ("B", "D") else 0)
        or counts["supervised_rows"]
        != counts["supervised_updates"] * design["batch_size"]
        or counts["offline_rows"] != (0 if online else dose * design["batch_size"])
    ):
        raise ValueError(
            "Actual interactions or sampled rows differ from factorial dose"
        )
    if algorithm == "ppo":
        if not 0 < counts["ppo_joint_updates"] <= (dose // 2048) * 10 * 8:
            raise ValueError("Unexpected PPO minibatch exposure")
    elif algorithm == "sac":
        n = dose - 512
        if (
            any(
                counts[k] != n
                for k in (
                    "actor_updates",
                    "joint_critic_updates",
                    "temperature_updates",
                )
            )
            or counts["replay_rows"] != 64 * n
        ):
            raise ValueError("SAC exposure differs from native treatment")
    else:
        roles = ["actor_updates"] + (
            ["joint_critic_updates", "value_updates"] if algorithm == "iql" else []
        )
        if any(counts[k] != dose for k in roles):
            raise ValueError("Incomplete offline optimizer dose")
    for ck in design["online_diagnostics"] if online else [dose]:
        key = f"{actor}@{ck}"
        # Map logical names, never designate a new unregistered artifact after fitting.
        role = f"actor-{ck}.zip" if online else "checkpoint"
        ref = native["outputs"][role]
        if ref["sha256"] != binding["policies"][key]:
            raise ValueError("Evaluated snapshot differs from audited fit")
    return counts


def read_attempt_history(root, scheduler_index, *, custody=None):
    """Read every claim in an externally pinned scheduler export, including stopped claims."""
    census = read_json(root, scheduler_index)
    if census["schema"] != "football-final-attempt-census/v1":
        raise ValueError("Unexpected scheduler export")
    attempts = {}
    for ref in census["claims"]:
        record = read_json(root, ref)
        claim = (record["claim_id"], record["cell"])
        if (
            not all(claim)
            or claim in attempts
            or record["status"] not in ("failed", "stopped", "completed")
        ):
            raise ValueError("Unknown or duplicated claim")
        cell_root = custody.native_root(claim[1]) if custody is not None else root
        # The supervisor seals raw usage (when entry occurred), any partial files and failure.
        for artifact in record["retained"].values():
            Artifact(**artifact).verified_path(cell_root)
        used, done, pending = ({}, {}, None)
        torn = None
        if record["journal"] is not None:
            raw = read_bytes(cell_root, record["journal"])
            if raw and not raw.endswith(b"\n") and record["status"] != "completed":
                boundary = raw.rfind(b"\n") + 1
                torn = {"bytes": len(raw) - boundary, "sha256": digest(raw[boundary:])}
                raw = raw[:boundary]
            used, done, pending = usage_readback(raw)
        elif record["status"] == "completed":
            raise ValueError("Completed cell lacks a usage journal")
        if record["receipt"] is not None:
            native = read_json(cell_root, record["receipt"])
            if (native["claim_id"], native["cell"]) != claim or native[
                "status"
            ] != record["status"]:
                raise ValueError("Scheduler census differs from the native receipt")
        elif record["status"] == "completed":
            raise ValueError("Completed cell lacks its native receipt")
        if record["status"] == "completed" and (
            (pending and pending["cell"] == claim[1]) or record["failure"] is not None
        ):
            raise ValueError("Completed claim contains unresolved work")
        if record["status"] != "completed" and not record["failure"]:
            raise ValueError("Missing native or pre-entry failure")
        attempts[claim] = dict(
            claim_id=claim[0],
            cell=record["cell"],
            status=record["status"],
            receipt=record["receipt"],
            attempted=dict(used.get(claim[1], {})),
            completed=dict(done.get(claim[1], {})),
            pending=pending if pending and pending["cell"] == claim[1] else None,
            incomplete_journal_tail=torn,
            failure=record["failure"],
        )
    return attempts


def read_integrated(design, manifest: Artifact, *, roots: CustodyRoots, repository):
    """Final acceptance entry. The caller supplies an independently authenticated index.

    R6's native QA must have completed for every fit. Partial attempts remain listed
    separately and cannot provide endpoint or assessment credit.
    """
    accepted = blob(
        repository,
        "869b892b5d899cfd1c017a08e38fdb2bc75be09c",
        "configs/final_integration_v1.json",
    )
    if canonical(design) != canonical(json.loads(accepted)):
        raise ValueError(
            "Final readback requires the accepted F1A treatment and budgets"
        )
    root = roots.evidence
    index = read_json(root, asdict(manifest))
    if index["schema"] != "football-final-integrated-readback/v1":
        raise ValueError("Unknown integrated readback")
    attempts = read_attempt_history(root, index["attempt_census"], custody=roots)
    by_cell = {}
    for attempt in attempts.values():
        if attempt["status"] != "completed" or attempt["cell"] in by_cell:
            raise ValueError("Final matrix has an unsuccessful or repeated claim")
        by_cell[attempt["cell"]] = attempt
    binding = read_json(root, index["binding"])
    rows = read_json(root, index["rows"])
    fresh = {
        actor
        for actor, _, _ in endpoints(design)
        if actor.split(".")[0] in design["blocks"]
    }
    fields(index["fits"], fresh)
    views = index["views"]
    read_frozen_views(views, roots.offline)
    groups = {}
    starts = {}
    from results.final_readiness.resources import verify_pairing

    for actor, refs in index["fits"].items():
        if by_cell.get(actor, {}).get("receipt") != refs["receipt"]:
            raise ValueError("Fresh fit missing from scheduler census")
        algorithm, block, condition = actor.split(".")
        native_root = roots.native_root(actor)
        registration = read_json(native_root, refs["registration"])
        cell = registration["cells"][actor]
        version, recipe = design["conditions"][condition]
        online = algorithm in ("ppo", "sac")
        expected_view = (
            None
            if online and recipe == "original"
            else views[version][recipe]["sha256"]
        )
        if (cell["inputs"].get("dataset_view") or {}).get("sha256") != expected_view:
            raise ValueError("Fit used a different frozen training view")
        if (
            cell["inputs"]["environment" if online else "environment_seal"]["sha256"]
            != binding["environments"][version]
        ):
            raise ValueError("Fit and assessment factory seals differ")
        qa = read_json(native_root, refs["qa"])
        if registration["cells"][actor]["initial_tensors"] != qa["initial_tensors"]:
            raise ValueError(
                "Registered initialization differs from R6 native tensor roles"
            )
        initial = qa["native_initial"]
        if algorithm in ("ppo", "sac"):
            initial = initial["before"]
        if not isinstance(initial, dict) or not initial:
            raise ValueError("Missing actual pre-treatment initialization")
        pair = (algorithm, block)
        witness = digest(canonical(initial))
        if starts.setdefault(pair, witness) != witness:
            raise ValueError("Matched cells differ at actual native initialization")
        usage = by_cell[actor]["completed"]
        for k in set(qa["actual"]) - {"open_training_episodes"}:
            if usage.get(k, 0) != qa["actual"][k]:
                raise ValueError(
                    "Scheduler census differs from independent native exposure"
                )
        if (
            registration["scope"] in ("manufactured", "f1-pilot")
            or qa["external_wall_seconds"] is None
        ):
            raise ValueError(
                "Pilot or manufactured registration cannot supply a final factorial fit"
            )
        groups.setdefault((algorithm, block), {})[condition] = registration["cells"][
            actor
        ]
    for matched in groups.values():
        verify_pairing(matched)
    budgets = {
        a: verify_fit(design, a, refs, binding, roots.native_root(a))
        for a, refs in index["fits"].items()
    }
    fields(index["policies"], binding["policies"])
    panel = read_assessment(
        design,
        binding,
        binding_sha256=digest(canonical(binding)),
        rows=rows,
        rows_sha256=digest(canonical(rows)),
        originals=original_checkpoints(repository),
        artifact_bytes=lambda key: read_bytes(
            roots.policy_root(key), index["policies"][key]
        ),
    )
    verify_hybrid(panel, binding, index["hybrid_witnesses"], root)
    return panel, budgets
