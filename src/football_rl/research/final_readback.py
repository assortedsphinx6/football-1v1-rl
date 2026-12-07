"""Coordinator readback of final native evidence. All external digests come from custody."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from .benchmark import original_checkpoints
from .final_assessment import assignment, read_assessment
from .final_contract import Artifact, endpoints
from .protocol import canonical, digest, fields, integer


@dataclass(frozen=True)
class CustodyRoots:
    online: Path
    offline: Path
    heuristics: Path
    evidence: Path

    def __post_init__(self):
        for k, root in vars(self).items():
            if not root.is_absolute() or not root.is_dir():
                raise ValueError(f"Missing explicit absolute {k} custody root")
            object.__setattr__(self, k, root.resolve(strict=True))

    def policy_root(self, actor):
        names = actor.split("@")[0].split(".")
        if names[0] == "heuristic":
            return self.heuristics
        algorithm = names[1] if names[0] == "historical" else names[0]
        if algorithm in ("bc", "iql"):
            return self.offline
        if algorithm in ("ppo", "sac"):
            return self.online
        raise ValueError("Unknown policy family")

    def load(self, ref, *, algorithm, device):
        """Bind custody only for this load; return the downstream public policy."""
        if algorithm in ("ppo", "sac"):
            from .final_online import load_online, online_custody

            root, bind, loader = self.online, online_custody, load_online
        elif algorithm in ("bc", "iql"):
            from .final_offline import load_offline, custody

            root, bind, loader = self.offline, custody, load_offline
        else:
            raise ValueError("Unsupported learner")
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


def verify_hybrid(panel, binding, cases, root):
    """Reconstruct each LL/LA pair from separately retained raw native terminal records."""
    from .final_controllers import terminal_witness, verify_prefix_pair

    expected = {key for key in panel if key.stage == "hybrid"}
    used = set()
    for entry in cases:
        from .final_contract import Assessment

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
        cell["algorithm"] != algorithm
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
        ref = native["outputs"][refs["checkpoints"][str(ck)]]
        if ref["sha256"] != binding["policies"][key]:
            raise ValueError("Evaluated snapshot differs from audited fit")
    return counts


def read_integrated(design, manifest: Artifact, *, roots: CustodyRoots, repository):
    """Final acceptance entry. The caller supplies an independently authenticated index.

    R6's native QA must have completed for every fit. Partial attempts remain listed
    separately and cannot provide endpoint or assessment credit.
    """
    root = roots.evidence
    index = read_json(root, asdict(manifest))
    if index["schema"] != "football-final-integrated-readback/v1":
        raise ValueError("Unknown integrated readback")
    binding = read_json(root, index["binding"])
    rows = read_json(root, index["rows"])
    fresh = {
        actor
        for actor, _, _ in endpoints(design)
        if actor.split(".")[0] in design["blocks"]
    }
    fields(index["fits"], fresh)
    budgets = {
        a: verify_fit(design, a, refs, binding, root)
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
