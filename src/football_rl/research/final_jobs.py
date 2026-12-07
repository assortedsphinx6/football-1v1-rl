"""Build prospective native jobs. Preparing a plan never mirrors it or enters a worker."""

from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np

from ..config import PitchConfig
from ..env import Scenario
from .benchmark import original_checkpoints
from .final_contract import (
    Artifact,
    Assessment,
    Fit,
    assessment_slots,
    dataset_slots,
    endpoints,
)
from .final_data import reference
from .lifecycle import write_new
from .protocol import canonical, digest, file_digest, safe_path
from results.final_readiness.claims import require
from results.final_readiness.pilot import projection

REPO = Path(__file__).resolve().parents[3]
DESIGN = json.loads((REPO / "configs/final_integration_v1.json").read_bytes())
PILOT = json.loads((REPO / "results/final_readiness/pilot-proposal.json").read_bytes())
ROLES = DESIGN["rng_roles"]
ONLINE = ("ppo", "sac")
OFFLINE = ("bc", "iql")


def put(root, key, value):
    path = safe_path(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_new(path, value)
    except FileExistsError:
        require(
            path.read_bytes() == canonical(value), f"conflicting frozen input: {key}"
        )
    return reference(root, path)


def store(root, key, value):
    return put(root, "inputs/" + key + "-" + digest(canonical(value)) + ".json", value)


def stage_file(root, source, expected):
    source = Path(source)
    require(
        file_digest(source) == expected,
        "input differs from independently pinned source: " + str(source),
    )
    path = safe_path(root, "inputs/files/" + expected + source.suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        import shutil

        with source.open("rb") as a, path.open("xb") as b:
            shutil.copyfileobj(a, b)
    ref = reference(root, path)
    require(ref.sha256 == expected, "staged bytes differ")
    return ref


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def source_files():
    files = (
        git(
            "ls-files",
            "src/football_rl",
            "results/final_readiness",
            "configs",
            "pyproject.toml",
        )
        .decode()
        .splitlines()
    )
    return {
        p: file_digest(REPO / p) for p in files if p.endswith((".py", ".json", ".toml"))
    }


@lru_cache(maxsize=110000)
def latent(sid):
    return {
        k: float(v) for k, v in asdict(Scenario.from_id(sid, PitchConfig())).items()
    }


def schedule(ids, version, domains, *, stage, opponents=None):
    choices = (
        ("direct", "dribbling")
        if version == "v1"
        else ("fixed_actual", "pressure_actual")
    )
    rows = []
    for i, sid in enumerate(ids):
        s = sid % 2
        rows.append(
            dict(
                physical_id=sid,
                stratum=s,
                opponent=opponents[i] if opponents else choices[s],
                occurrence=i if stage == "training" else 0,
                latent_sha256=digest(canonical(latent(sid))),
            )
        )
    return rows


def production_pools(base):
    """Only expand an operator-selected, cleared namespace; intervals are half open."""
    require(
        type(base) is int and base >= 0 and base % 2 == 0,
        "production base must be an even uint32",
    )
    physical = {}
    rng = {}
    cursor = base
    for role, size in [
        ("demo", 750),
        ("iid", 256),
        ("held-out", 256),
        ("diagnostic", 64),
    ] + [
        (f"train-{a}-{b}", 102402) for a in ONLINE for b in range(DESIGN["blocks"][a])
    ]:
        physical[role] = [cursor, cursor + size]
        cursor += size
    for scope in ["demo", "iid", "held_out", "diagnostic"] + [
        f"{a}-{b}" for a, blocks in DESIGN["blocks"].items() for b in range(blocks)
    ]:
        for role in ROLES:
            rng[scope + "/" + role] = [cursor, cursor + 1]
            cursor += 1
    require(cursor <= 2**32, "namespace exceeds uint32")
    return physical, rng


def training_order(span, seed):
    lo, hi = span
    rng = np.random.default_rng(seed)
    return (
        np.column_stack([rng.permutation(np.arange(lo + i, hi, 2)) for i in (0, 1)])
        .ravel()[:-1]
        .tolist()
    )


class Jobs:
    def __init__(self, root, job, host, runtime, seconds, cap, physical, rng, *, pilot):
        self.root, self.job, self.host, self.runtime = root, job, host, runtime
        self.seconds, self.cap, self.physical, self.rng = seconds, cap, physical, rng
        self.scope = "f1-pilot" if pilot else "f1-production"
        self.pilot = pilot
        self.source = git("rev-parse", "HEAD").decode().strip()
        self.files = source_files()
        self.cells = {}
        self.env = {
            v: store(
                root,
                "factory",
                dict(
                    version=v,
                    configuration=self.files["configs/final_integration_v1.json"],
                    source=self.files["src/football_rl/research/final_env.py"],
                ),
            )
            for v in ("v1", "v2")
        }
        self.design = self.asset("configs/final_integration_v1.json")
        self.controllers = self.asset("src/football_rl/research/final_controllers.py")
        self.controller_refs = {
            n: store(root, "controller", dict(name=n, driver=asdict(self.controllers)))
            for n in DESIGN["heuristics"]
        }

    def asset(self, path):
        return stage_file(self.root, REPO / path, self.files[path])

    def domains(self, scope):
        seed = {r: self.rng[scope + "/" + r][0] for r in ROLES}
        values = {
            r: digest(
                canonical(
                    [self.scope, self.host, scope + "/" + r, n]
                    if self.pilot
                    else [self.scope, scope + "/" + r, n]
                )
            )
            for r, n in seed.items()
        }
        return seed, values

    def add(
        self,
        name,
        stage,
        version,
        domains,
        sched,
        inputs,
        limits,
        exact,
        receipt,
        required,
        **fields,
    ):
        require(name not in self.cells, "duplicate job cell")
        counts = dict.fromkeys(DESIGN["receipt_schema"]["counts"], 0)
        counts.update(limits)
        self.cells[name] = dict(
            stage=stage,
            version=version,
            format="r7-native",
            host_id=self.host,
            domains=domains,
            schedule=sched,
            inputs={k: asdict(v) for k, v in inputs.items()},
            limits=counts,
            exact=exact,
            receipt_path=receipt,
            required_outputs=required,
            resource_limits=dict(wall_seconds=self.seconds, output_bytes=self.cap),
            **fields,
        )

    def collection(self):
        from .final_prepare import prepare_collection
        from .final_data import _assignments

        seed, domains = self.domains("demo")
        rng = store(self.root, "demo-rng", domains)
        slots = list(dataset_slots(DESIGN))
        lo, hi = self.physical["demo"]
        gen = np.random.default_rng(seed["split_assignment"])
        pools = [
            iter(gen.permutation(np.arange(lo + i, hi, 2)).tolist()) for i in range(2)
        ]
        starts = []
        for slot in slots:
            sid = next(pools[slot.stratum])
            starts.append(
                dict(
                    stratum=slot.stratum,
                    split=slot.split,
                    ordinal=slot.ordinal,
                    physical_id=sid,
                    scenario=latent(sid),
                )
            )
        starts = store(self.root, "starts", starts)
        driver = self.asset("src/football_rl/research/final_data.py")
        for v in ("v1", "v2"):
            name = "demo-" + v
            plan, assigned = prepare_collection(
                v,
                starts=starts,
                rng_manifest=rng,
                factory=self.env[v],
                controllers={
                    n: self.controller_refs[n]
                    for n in ("greedy", "rush", "angle", "random")
                },
                source_commit=self.source,
                config=self.design,
                driver=driver,
                runtime=self.runtime,
                output_root=str(self.root),
                cell=name,
            )
            rows = _assignments(self.root, assigned)[2]
            sched = [
                dict(
                    **{
                        k: r["episode"][k]
                        for k in ("physical_id", "opponent", "occurrence")
                    },
                    stratum=r["stratum"],
                    controller=r["controller"],
                    latent_sha256=r["reset_seal"],
                )
                for r in rows
            ]
            exact = dict(attempted_resets=len(rows), completed_episodes=len(rows))
            self.add(
                name,
                "collection",
                v,
                domains,
                sched,
                dict(
                    config=self.design,
                    driver=driver,
                    rng_manifest=rng,
                    plan=plan,
                    assignment=assigned,
                ),
                dict(exact, collection_steps=160 * len(rows)),
                exact,
                f"collection/{v}/receipt.json",
                ["collection", "rows", "usage"],
            )

    def fits(self, algo, block, views):
        from .final_prepare import prepare_fit

        online = algo in ONLINE
        role = (algo if online else "offline") if self.pilot else f"{algo}-{block}"
        seeds, domains = self.domains(role)
        driver = self.asset(
            f"src/football_rl/research/final_{'online' if online else 'offline'}.py"
        )
        cfg = self.asset(
            "configs/m3_official.json" if online else "configs/m4_offline.json"
        )
        if online:
            ids = (
                projection(PILOT, self.host)["training"][algo]
                if self.pilot
                else training_order(
                    self.physical[f"train-{algo}-{block}"], seeds["reset_order"]
                )
            )
            rng = store(
                self.root,
                "online-rng",
                dict(
                    schema="football-final-online-rng/v1",
                    algorithm=algo,
                    block=block,
                    shot_domain=domains["episode_shot"],
                    policy_domain=domains["policy_action"],
                    seeds={
                        k: seeds[k]
                        for k in (
                            "actor_init",
                            "critic_init",
                            "policy_action",
                            "online_sampling",
                            "prefit_row",
                            "reset_order",
                        )
                    },
                ),
            )
        else:
            rng = store(
                self.root,
                "offline-rng",
                dict(
                    schema="football-final-offline-rng/v1",
                    blocks=[
                        {
                            k: self.domains("offline" if self.pilot else f"{algo}-{b}")[
                                0
                            ][k]
                            for k in ("actor_init", "critic_init", "offline_row")
                        }
                        for b in range(1 if self.pilot else 3)
                    ],
                ),
            )
        for arm in ("BD" if self.pilot else "ABCD"):
            name = f"{algo}.{block}.{arm}"
            v, recipe = DESIGN["conditions"][arm]
            view = views[arm] if not online or recipe == "improved" else None
            if online:
                dose = 2048 if self.pilot else DESIGN["online_transitions_per_fit"]
                batches = (8 if self.pilot else DESIGN["prefit_batches"]) if view else 0
                steps = [0, dose] if self.pilot else DESIGN["online_diagnostics"]
                sched = schedule(ids, v, domains, stage="training")
                ordered = store(
                    self.root,
                    "online-order",
                    [[r["physical_id"], r["opponent"]] for r in sched],
                )
                native = dict(
                    schema="football-final-online-plan/v1",
                    cell=name,
                    version=v,
                    device="cpu",
                    environment_sha256=self.env[v].sha256,
                    rng_sha256=rng.sha256,
                    view_sha256=view.sha256 if view else None,
                    schedule=asdict(ordered),
                    config=asdict(cfg),
                    driver=asdict(driver),
                )
                if self.pilot:
                    native.update(
                        scope=self.scope,
                        checkpoints=steps,
                        train_steps=dose,
                        prefit_batches=batches,
                    )
                plan = store(self.root, "online-plan", native)
                fit = Fit(algo, block, arm, self.env[v], rng, view, plan)
                inputs = dict(
                    environment=self.env[v],
                    plan=plan,
                    schedule=ordered,
                    config=cfg,
                    driver=driver,
                    rng_manifest=rng,
                )
                if view:
                    inputs["dataset_view"] = view
                exact = dict(
                    train_steps=dose,
                    supervised_rows=128 * batches,
                    supervised_updates=batches,
                )
                if algo == "sac":
                    exact.update(
                        actor_updates=dose - 512,
                        joint_critic_updates=dose - 512,
                        temperature_updates=dose - 512,
                        replay_rows=64 * (dose - 512),
                    )
                limits = dict(
                    exact,
                    attempted_resets=dose + 1,
                    completed_episodes=dose,
                    open_training_episodes=1,
                )
                if algo == "ppo":
                    limits["ppo_joint_updates"] = dose // 2048 * 80
                self.add(
                    name,
                    "training",
                    v,
                    domains,
                    sched,
                    inputs,
                    limits,
                    exact,
                    f"work/{self.job}/{name}/outputs/{name}/receipt.json",
                    ["usage", f"actor-{dose}.zip"],
                    algorithm=algo,
                    block=block,
                    condition=arm,
                    fit=asdict(fit),
                    snapshots=steps,
                )
            else:
                fit = prepare_fit(
                    algo,
                    block,
                    arm,
                    views=views,
                    environments=self.env,
                    rng_manifest=rng,
                    config=cfg,
                    driver=driver,
                    runtime=self.runtime,
                    output_root=str(self.root),
                    scope=self.scope,
                )
                inputs = dict(
                    config=cfg,
                    driver=driver,
                    environment_seal=self.env[v],
                    rng_manifest=rng,
                    dataset_view=view,
                    execution_plan=fit.execution_plan,
                )
                dose = 8 if self.pilot else DESIGN["offline_batches"]
                exact = dict(actor_updates=dose, offline_rows=dose * 128)
                if algo == "iql":
                    exact.update(value_updates=dose, joint_critic_updates=dose)
                self.add(
                    name,
                    "offline",
                    v,
                    domains,
                    [],
                    inputs,
                    exact,
                    exact,
                    f"offline/{name}/receipt.json",
                    ["usage", "fit", "checkpoint"],
                    algorithm=algo,
                    block=block,
                    condition=arm,
                    fit=asdict(fit),
                )

    def evaluation(self, stage, actors):
        """One native env/cursor per actor/checkpoint/version/bank; pilot also splits by opponent."""
        panels = {
            k: list(range(*self.physical[r]))
            for k, r in (
                ("iid", "iid"),
                ("held_out", "held-out"),
                ("diagnostic", "diagnostic"),
            )
            if r in self.physical
        }
        bank_domains = {
            k: self.domains("assessment" if self.pilot else k)[1] for k in panels
        }
        binding = dict(
            panels=panels,
            streams={
                k: {r: d[r] for r in ("episode_shot", "policy_action")}
                for k, d in bank_domains.items()
            },
            policies={k: a.sha256 for k, a in actors.items()},
            environments={v: a.sha256 for v, a in self.env.items()},
        )
        seal = store(self.root, "assessment-binding", binding)
        driver = self.asset("src/football_rl/research/final_evaluate.py")
        if self.pilot:
            cases = (
                Assessment("timing", "heuristic.greedy", 0, v, bank, i)
                for v in ("v1", "v2")
                for bank, ids in panels.items()
                for i in range(len(ids))
            )
        else:
            cases = (c for c in assessment_slots(DESIGN) if c.stage == stage)
        groups = defaultdict(list)
        from .final_assessment import assignment

        for case in cases:
            e = assignment(case, binding)
            groups[
                (
                    case.actor,
                    case.checkpoint,
                    case.version,
                    case.bank,
                    e.opponent if self.pilot else None,
                )
            ].append(case)
        for (actor, dose, v, bank, opp), cases in groups.items():
            name = ".".join(
                map(str, [stage, actor, dose, v, bank] + ([opp] if opp else []))
            )
            rng = store(self.root, "assessment-rng", bank_domains[bank])
            plan = store(
                self.root,
                "assessment-plan",
                dict(
                    cell=name,
                    config=asdict(self.design),
                    driver=asdict(driver),
                    runtime=asdict(self.runtime),
                ),
            )
            eps = [assignment(c, binding) for c in cases]
            sched = schedule(
                [e.physical_id for e in eps],
                v,
                bank_domains[bank],
                stage="assessment",
                opponents=[e.opponent for e in eps],
            )
            exact = dict(attempted_resets=len(cases), completed_episodes=len(cases))
            limits = dict(exact)
            phase = "diagnostic" if stage == "diagnostic" else "assessment"
            limits[phase + "_steps"] = len(cases) * 160
            self.add(
                name,
                phase,
                v,
                bank_domains[bank],
                sched,
                dict(
                    actor=actors[f"{actor}@{dose}"],
                    binding=seal,
                    config=self.design,
                    driver=driver,
                    rng_manifest=rng,
                    plan=plan,
                ),
                limits,
                exact,
                f"work/{self.job}/{name}/outputs/evaluation/receipt.json",
                ["rows", "terminals", "usage"],
                cases=[asdict(c) for c in cases],
                opponent=opp,
            )

    def record(self, parents):
        namespace = {**self.physical, **self.rng}
        owner = parents.get("collect")
        shared = (
            {k: dict(registration_sha256=owner.sha256, role=k) for k in namespace}
            if owner
            else {}
        )
        return dict(
            schema="football-f1-host-registration/v1",
            status="prepared",
            scope=self.scope,
            allocation=self.job,
            host_id=self.host,
            source_commit=self.source,
            source_files=self.files,
            custody_root=str(self.root),
            worker_seconds=self.seconds,
            output_bytes_max=self.cap,
            runtime=asdict(self.runtime),
            runtime_sha256=self.runtime.sha256,
            namespace={} if owner else namespace,
            physical_ids=self.physical,
            shared_pools=shared,
            pool_owners={owner.sha256: asdict(owner)} if owner else {},
            order=list(self.cells),
            cells=self.cells,
        )
