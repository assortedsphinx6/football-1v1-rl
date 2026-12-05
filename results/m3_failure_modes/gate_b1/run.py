"""Single authorized Gate B1 pass. Supply a fresh output directory as the only argument."""
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import resource
import shlex
import signal
import sys
import time
from contextlib import ExitStack
from importlib.metadata import version
from unittest.mock import patch

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
SOURCE = ROOT / "src"
FIT = ROOT / "results/m4_fits"
DATA = ROOT / "results/m4_dataset"
N = 9245
BATCH = 512
TINY = 1e-12
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in THREAD_ENV:
    os.environ[key] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["MKL_DYNAMIC"] = "FALSE"
sys.path.insert(0, str(SOURCE))
BASE = "86b8d09d66433b784c3b7de793a7778e1032d868"
MAN = "1486614c9bbe60b0105bcad2685a08fe27615c43ba9ae6ca0fc450ac3128b77b"
PART = "84371926b97bd2aa36d3d1f8ae773d0cd93b9ead74cd8be5ee5f68620c6abad9"
INDEX = "42b7dbb8e21aba94678a62b99d136b6de0ce93050f2432cf353d8839fdb663d3"
counts = dict(endpoint_rows=0, next_value_rows=0, endpoint_loads=0, objective_passes=0,
              control_passes=0, autograd_calls=0, gradient_rows=0, bc_gradient_rows=0,
              validation_inference_rows=0, final_bank_rows=0, fresh_ids=0)
checks = dict(status="in progress", counts=counts, forbidden_calls={}, endpoints={})
provenance = dict(protocol_commit=BASE, command=shlex.join(sys.orig_argv),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  interpreter=sys.executable, python=platform.python_version(),
                  platform=platform.platform(), cwd=str(Path.cwd()), inputs_before={})


def need(condition, message):
    if not condition:
        raise ValueError(message)


def resources():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    checks.update(elapsed_seconds=time.monotonic() - START, peak_rss_bytes=peak)
    need(peak < 2 * 1024**3 and checks["elapsed_seconds"] < 900, "resource cap")


def watchdog(*_):
    resources()


def save(name, obj):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def receipt():
    save("checks.json", checks)
    save("provenance.json", provenance)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def authenticate(path, wanted):
    name = str(path.relative_to(ROOT))
    actual = digest(path)
    provenance["inputs_before"][name] = actual
    need(actual == wanted, f"input digest {name}")


def read(path):
    return json.loads(path.read_text())


def inputs():
    authenticate(DATA / "manifest.json", MAN)
    authenticate(FIT / "set.json", INDEX)
    manifest, catalog = read(DATA / "manifest.json"), read(FIT / "set.json")
    for name, sha in manifest["files"].items():
        authenticate(DATA / name, sha)
    authenticate(ROOT / "configs/m4_offline.json", manifest["config_sha256"])
    cfg = read(ROOT / "configs/m4_offline.json")
    authenticate(ROOT / cfg["environment"]["config"], cfg["environment"]["sha256"])
    for name in ("__init__.py", "config.py", "env.py", "opponents.py", "geometry.py",
                 "offline_data.py", "offline_learning.py"):
        authenticate(SOURCE / "football_rl" / name, manifest["provenance"]["source_hashes"][name])
    for name, files in catalog["runs"].items():
        for artifact in ("run.json", "checkpoint.pt", "diagnostics.json"):
            authenticate(FIT / name / artifact, files[artifact]["sha256"])
    need(len(catalog["runs"]) == 6 and catalog["manifest_sha256"] == MAN
         and manifest["partition_hashes"]["train"] == PART, "input catalog")
    return cfg["learning"], manifest


def prepare(manifest):
    with np.load(DATA / "transitions.npz", allow_pickle=False) as bank:
        split = bank["split"]
        rows = np.flatnonzero(split == 0)
        partition = dict(read(DATA / "partition.json"))
        need(all(partition[int(s)] == p for s, p in zip(bank["scenario_id"], split)), "split crossing")
        d = {key: bank[key][rows] for key in bank.files}
    need(len(rows) == N and data.array_hash(d) == PART, "training partition")
    phase = d["obs"][:, 12]
    need(np.array_equal(np.bincount(phase.astype(int)), [7990, 1255]), "incoming phases")
    need(all(np.isfinite(a).all() for a in d.values()), "nonfinite input")
    meta = [e for e in read(DATA / "episodes.json") if e["split"] == "train"]
    starts = np.unique(d["scenario_id"])
    need(len(meta) == len(np.unique(d["episode"])) == 240 and len(starts) == 96, "episode count")
    ret, remaining, outcome = np.zeros(N), np.zeros(N, int), np.zeros(N, int)
    for e in meta:
        ix = np.flatnonzero(d["episode"] == e["episode"])
        end = ix[-1]
        need(len(ix) == e["rows"] and np.array_equal(d["step"][ix], np.arange(len(ix)))
             and np.all(d["scenario_id"][ix] == e["scenario_id"])
             and d["terminated"][end] and d["terminated"][ix].sum() == 1
             and not d["truncated"][ix].any() and e["reward"] == d["reward"][end], "episode integrity")
        acc = 0.
        for i in ix[::-1]:
            acc = float(d["reward"][i]) + .99 * acc
            ret[i] = acc
        remaining[ix] = len(ix) - 1 - d["step"][ix]
        outcome[ix] = d["outcome"][end]
    common = []
    for sid in starts:
        ix = np.flatnonzero((d["scenario_id"] == sid) & (d["step"] == 0))
        if len(ix) == 1:
            continue
        ix = ix[np.argsort(d["behavior"][ix])]
        need(np.array_equal(d["behavior"][ix], np.arange(4))
             and (d["obs"][ix] == d["obs"][ix[0]]).all(), "common reset identity")
        common.append(ix)
    need(len(common) == 48, "matched resets")
    phases = {f"phase{p}": phase == p for p in range(2)}
    behaviors = {name: d["behavior"] == i for i, name in enumerate(data.BEHAVIORS)}
    groups = {"all": np.ones(N, bool), **phases}
    groups.update({f"{b}/{p}": bm & pm for b, bm in behaviors.items() for p, pm in phases.items()})
    group11 = list(groups)
    families = {"phase": list(phases), "behavior_phase": group11[3:]}
    breakdowns = dict(behavior=behaviors,
                      terminal={"terminal": d["terminated"], "nonterminal": ~d["terminated"]},
                      return_sign={"negative": ret < 0, "zero": ret == 0, "positive": ret > 0},
                      opponent={s: d["opponent"] == i for i, s in enumerate(manifest["codes"]["opponent"])},
                      steps={"0": remaining == 0, "1-5": (remaining >= 1) & (remaining <= 5),
                             "6-20": (remaining >= 6) & (remaining <= 20), ">20": remaining > 20},
                      outcome={s: outcome == i for i, s in enumerate(manifest["codes"]["outcome"])})
    for family, masks in breakdowns.items():
        families[family] = []
        for key, mask in masks.items():
            label = f"{family}/{key}"
            groups[label] = mask
            families[family].append(label)
    for family, labels in families.items():
        need((sum(groups[g].astype(int) for g in labels) == 1).all(), "partition " + family)
    provenance.update(train_array_sha256=PART, ascending_file_row_indices_le_i64_sha256=
                      hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(), training_rows=N,
                      training_episodes=len(meta), training_starts=len(starts), shared_resets=len(common),
                      group_counts={g: int(m.sum()) for g, m in groups.items()})
    tensors = {k: torch.from_numpy(d[k]) for k in ("obs", "action", "reward", "terminated", "next_obs")}
    return d, tensors, ret, groups, families, group11, np.array(common)


def frozen(name, c):
    method, seed = name.split("-s")
    pack = torch.load(FIT / name / "checkpoint.pt", weights_only=True, map_location="cpu")
    need(pack["method"] == method and pack["kind"] == "official" and pack["seed"] == int(seed)
         and pack["config_sha256"] == provenance["inputs_before"]["configs/m4_offline.json"]
         and pack["manifest_sha256"] == MAN, "checkpoint metadata")
    model = torch.nn.Module()
    model.actor = learn.Actor(c)
    if method == "iql":
        hidden = c["critic_value_hidden"]
        for component in ("critics", "targets"):
            setattr(model, component, torch.nn.ModuleList(learn.mlp(16, hidden, 1) for _ in range(2)))
        model.value = learn.mlp(14, hidden, 1)
    keys = model.state_dict()
    state = pack["state"]
    need(keys.keys() == state.keys() and all(v.shape == keys[k].shape and v.dtype == keys[k].dtype
         and torch.isfinite(v).all() for k, v in state.items()), "strict tensor schema")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    if method == "iql":
        model.actor.requires_grad_(True)
    counts["endpoint_loads"] += 1
    return model


def project(a):
    return a / torch.linalg.vector_norm(a, dim=1, keepdim=True).clamp_min(1)


def forward(model, t, c, iql, check):
    pieces = {}
    for start in range(0, N, BATCH):
        resources()
        ix = slice(start, start + BATCH)
        s, a = t["obs"][ix], t["action"][ix]
        loc = model.actor.location(s)
        pred = loc.clamp(-1, 1)
        pp, ap = project(pred.double()), project(a.double())
        vals = dict(nll=-learn.log_likelihood(loc, model.actor.scale(), a),
                    pred_x=pred[:, 0], pred_y=pred[:, 1], observed_x=a[:, 0], observed_y=a[:, 1],
                    mse=(pred-a).square().mean(1), projected_mse=(pp-ap).square().mean(1),
                    projected_x=pp[:, 0], projected_y=pp[:, 1], observed_projected_x=ap[:, 0],
                    observed_projected_y=ap[:, 1], radial_excess=(pred.double().norm(dim=1)-1).relu(),
                    projected_fraction=pred.double().norm(dim=1) > 1)
        counts["endpoint_rows"] += len(s)
        need(counts["endpoint_rows"] <= 6*N, "forward row limit")
        if iql:
            sa = torch.cat([s, a], dim=1)
            q1, q2 = [net(sa).flatten() for net in model.critics]
            t1, t2 = [net(sa).flatten() for net in model.targets]
            q = torch.minimum(t1, t2)
            v, nv = model.value(s).flatten(), model.value(t["next_obs"][ix]).flatten()
            counts["next_value_rows"] += len(s)
            reward, term = t["reward"][ix], t["terminated"][ix]
            y = learn.bellman(reward, term, nv, c["gamma"])
            expected = reward.double().numpy().copy()
            ongoing = ~term.numpy()
            expected[ongoing] += .99 * nv.double().numpy()[ongoing]
            err = float(np.max(np.abs(expected - y.numpy())))
            check["bellman_max_abs_error"] = max(check["bellman_max_abs_error"], err)
            check["terminal_targets_checked"] += int(term.sum())
            need(err <= 2e-7 and torch.equal(y[term], reward[term]), "production Bellman mismatch")
            vals.update(q=q, target1=t1, target2=t2, online1=q1, online2=q2, v=v, next_v=nv, y=y,
                        y_minus_online1=y-q1, y_minus_online2=y-q2, online_gap=abs(q1-q2),
                        target_gap=abs(t1-t2), advantage=q-v, weight=learn.weights(q, v, c))
        for key, value in vals.items():
            need(torch.isfinite(value).all(), "nonfinite " + key)
            pieces.setdefault(key, []).append(value.double().numpy())
    return {k: np.concatenate(parts) for k, parts in pieces.items()}



def csv_rows(filename, rows):
    path = OUT / filename
    fields = list(dict.fromkeys(k for r in rows for k in r))
    if path.exists():
        with path.open() as f:
            fields = next(csv.reader(f))
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fields)
        if new:
            w.writeheader()
        w.writerows(rows)


CRITIC = ("q", "target1", "target2", "online1", "online2", "v", "next_v", "y")
IQL_FIELDS = (*CRITIC, "y_minus_online1", "y_minus_online2", "online_gap", "target_gap",
              "advantage", "weight")


def summarize(name, vals, ret, groups, families, check):
    vals["behavior_return"] = ret
    rows, bounds = [], []
    sums = {}
    for group, mask in groups.items():
        n = int(mask.sum())
        base = dict(endpoint=name, group=group, rows=n)
        row = dict(base)
        sums[group] = {}
        for k in dict.fromkeys([*vals, *IQL_FIELDS]):
            value = vals[k][mask] if k in vals else None
            row[k] = None
            if value is not None:
                sums[group][k] = float(value.sum())
                if n:
                    row[k] = sums[group][k] / n
        for k in ("mse", "projected_mse"):
            row[k.replace("mse", "rmse")] = math.sqrt(row[k]) if n else None
        row["ess_fraction"] = row["weight_min"] = row["weight_max"] = row["cap_fraction"] = None
        if "weight" in vals and n:
            w = vals["weight"][mask]
            row.update(weight_min=float(w.min()), weight_max=float(w.max()),
                       cap_fraction=float((w == 100).mean()), ess_fraction=float(w.mean()**2/(w*w).mean()))
        rows.append(row)
        if "q" in vals:
            for k in CRITIC:
                z = vals[k][mask]
                lo, hi = np.maximum(-1-z, 0), np.maximum(z-1, 0)
                outside = (lo+hi) > 0
                bounds.append(dict(**base, quantity=k, below=int((lo>0).sum()), above=int((hi>0).sum()),
                                   outside=int(outside.sum()), fraction=float(outside.mean()) if n else None,
                                   min=float(z.min()) if n else None, max=float(z.max()) if n else None,
                                   mean_lower_excess=float(lo.mean()) if n else None,
                                   mean_upper_excess=float(hi.mean()) if n else None,
                                   mean_excess_if_outside=float((lo+hi)[outside].mean()) if outside.any() else None,
                                   max_excess=float((lo+hi).max()) if n else None))
    for family, labels in families.items():
        maxerr = max(abs(sum(sums[g][k] for g in labels)-total) for k, total in sums["all"].items())
        check.setdefault("partition_sum_max_abs_errors", {})[family] = maxerr
        need(maxerr <= 1e-7, "group reconciliation " + family)
    csv_rows("groups.csv", rows)
    if bounds:
        csv_rows("bounds.csv", bounds)
    official = read(FIT / name / "diagnostics.json")
    ref, = [r["groups"]["all"] for r in official if r["update"] == 5000 and r["partition"] == "train"]
    actual = dict(nll=rows[0]["nll"], action_rmse=rows[0]["rmse"])
    expected = {k: ref[k] for k in actual}
    if "q" in vals:
        actual.update(q_min=float(vals["q"].min()), q_max=float(vals["q"].max()), ess_fraction=rows[0]["ess_fraction"])
        expected.update(q_min=ref["target_q_range"][0], q_max=ref["target_q_range"][1],
                        ess_fraction=ref["ess"]/N)
    check["recorded_diagnostic_comparison"] = {
        k: dict(observed=v, recorded=expected[k], abs_error=abs(v-expected[k])) for k, v in actual.items()}
    need(ref["rows"] == N and all(abs(v-expected[k]) <= 2e-5 for k, v in actual.items()), "endpoint parity")


def rankings(name, common, d, vals, ret):
    w = vals["weight"][common]
    actions = d["action"][common].astype(float)
    returns = ret[common]
    labels = data.BEHAVIORS
    records = []
    for j, behavior in enumerate(labels):
        higher = (w > w[:, j, None]).sum(1)
        ties = (w == w[:, j, None]).sum(1)
        records.append(dict(endpoint=name, comparison=behavior, subset="rank", starts=len(w),
                            mean_rank=float((1+higher+(ties-1)/2).mean()),
                            first_including_ties=int((higher==0).sum()),
                            unique_first=int(((higher==0)&(ties==1)).sum()),
                            mean_weight=float(w[:, j].mean())))
    for i, j in itertools.combinations(range(4), 2):
        gap = np.linalg.norm(actions[:, i]-actions[:, j], axis=1)
        for subset, mask in (("all", np.ones(len(w), bool)), ("action_l2_gt_0.5", gap > .5)):
            n = int(mask.sum())
            diff = np.log(w[mask, i])-np.log(w[mask, j])
            ret_delta = returns[mask, i]-returns[mask, j]
            rankable = (diff != 0) & (ret_delta != 0)
            records.append(dict(endpoint=name, comparison=f"{labels[i]} minus {labels[j]}", subset=subset,
                                starts=n, first_higher=int((diff>0).sum()), equal=int((diff==0).sum()),
                                second_higher=int((diff<0).sum()), log_weight_gap=float(diff.mean()) if n else None,
                                mean_abs_log_gap=float(abs(diff).mean()) if n else None,
                                mean_action_distance=float(gap[mask].mean()) if n else None,
                                distinct_weight_and_return=int(rankable.sum()),
                                concordant_behavior_return=int(((diff*ret_delta)>0).sum())))
    csv_rows("within_start.csv", records)


def vector(actor, t, ix, weights, kind):
    params = tuple(actor.parameters())
    size = sum(p.numel() for p in params)
    total = np.zeros(size, dtype=np.float64)
    counts["control_passes" if kind == "control" else "objective_passes"] += 1
    need(counts["objective_passes"] <= 66 and counts["control_passes"] <= 3, "gradient pass cap")
    for start in range(0, len(ix), BATCH):
        resources()
        batch = ix[start:start+BATCH]
        loss = -actor.log_prob(t["obs"][batch], t["action"][batch])
        if weights is not None:
            loss = loss * weights[batch].detach()
        grads = torch.autograd.grad(loss.sum(), params)
        counts["autograd_calls"] += 1
        counts["gradient_rows"] += len(batch)
        total += torch.cat([g.flatten() for g in grads]).double().numpy()
        need(np.isfinite(total).all(), "nonfinite gradient")
    return total / len(ix)


def gradient_summary(u, w):
    a, b = float(np.linalg.norm(u)), float(np.linalg.norm(w))
    delta = float(np.linalg.norm(w-u))
    unstable = min(a, b) < TINY
    return dict(unit_norm=a, weighted_norm=b, delta_norm=delta, relative=delta/max(a, TINY),
                norm_ratio=b/a if a >= TINY else None, unstable=unstable,
                cosine=float(np.dot(u,w)/(a*b)) if not unstable else None)


def gradients(name, model, t, vals, groups, group11, check):
    w = torch.from_numpy(vals["weight"])
    units = torch.ones_like(w)
    vectors = {}
    records = []
    check["actor_named_parameter_order"] = [k for k, _ in model.actor.named_parameters()]
    for label in group11:
        ix = np.flatnonzero(groups[label])
        n = len(ix)
        a = vector(model.actor, t, ix, None, "unit")
        b = vector(model.actor, t, ix, w, "weighted")
        vectors[label] = (a, b)
        mean_w = float(w[ix].mean())
        scaled = gradient_summary(a, b/mean_w)
        records.append(dict(endpoint=name, group=label, rows=n, fraction=n/N, mean_w=mean_w,
                            **gradient_summary(a, b), normalized_norm=scaled["weighted_norm"],
                            normalized_relative=scaled["relative"], normalized_cosine=scaled["cosine"],
                            normalized_ratio=scaled["norm_ratio"], normalized_unstable=scaled["unstable"],
                            unit_contribution_norm=float(np.linalg.norm(a)*n/N),
                            weighted_contribution_norm=float(np.linalg.norm(b)*n/N)))
        if label == "all":
            control = vector(model.actor, t, ix, units, "control")
            comp = gradient_summary(a, control)
            check["unit_weight_control"] = comp
            need(comp["delta_norm"] <= 1e-8 if comp["unit_norm"] < TINY else comp["relative"] <= 1e-6,
                 "unit-weight control")
    check["gradient_reconciliation"] = {}
    for family, labels in (("phase", group11[1:3]), ("behavior_phase", group11[3:])):
        for j, objective in enumerate(("unit", "weighted")):
            reconstructed = sum(vectors[g][j] * groups[g].sum()/N for g in labels)
            comp = gradient_summary(vectors["all"][j], reconstructed)
            check["gradient_reconciliation"][f"{family}/{objective}"] = comp
            need(comp["delta_norm"] <= 1e-8 if comp["unit_norm"] < TINY else comp["relative"] <= 1e-4,
                 "gradient contribution reconciliation")
    csv_rows("gradients.csv", records)


def guards(stack):
    import gymnasium as gym
    from football_rl.env import FootballEnv, Scenario
    for obj, methods in (
        (FootballEnv, ("__init__", "reset", "step")), (Scenario, ("__init__", "from_id")),
        (gym, ("make", "make_vec")), (gym.envs.registration, ("make", "make_vec")),
        (data, ("schedule",)), (learn, ("schedule", "fit", "adam", "step", "polyak")),
        (learn.Learner, ("__init__", "update")), (torch.optim.Adam, ("__init__", "step")),
        (torch.Tensor, ("backward",)), (torch, ("save",))):
        for method in methods:
            key = obj.__name__ + "." + method
            checks["forbidden_calls"][key] = 0
            def forbidden(*args, _key=key, **kwargs):
                checks["forbidden_calls"][_key] += 1
                raise RuntimeError("forbidden call " + _key)
            stack.enter_context(patch.object(obj, method, forbidden))


def execute():
    global np, torch, data, learn
    c, manifest = inputs()
    import numpy as np
    import torch
    from football_rl import offline_data as data, offline_learning as learn
    need(Path(learn.__file__).resolve() == SOURCE / "football_rl/offline_learning.py", "source path")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    versions = {k: version(k) for k in ("numpy", "torch", "stable-baselines3", "gymnasium")}
    need(versions == manifest["provenance"]["versions"] and sys.version_info[:2] == (3,11), "versions")
    provenance.update(versions=versions, threads={k: os.environ[k] for k in THREAD_ENV},
                      torch_intraop=torch.get_num_threads(), torch_interop=torch.get_num_interop_threads(),
                      torch_parallel_info=torch.__config__.parallel_info(), batch_rows=BATCH,
                      limits=dict(worker_processes=1, threads=1, rss_bytes=2*1024**3, elapsed_seconds=900),
                      device="cpu", source_path=str(learn.__file__), config=c)
    with ExitStack() as stack:
        guards(stack)
        d, t, ret, groups, families, group11, common = prepare(manifest)
        receipt()
        for method in ("bc", "iql"):
            for seed in range(3):
                name = f"{method}-s{seed}"
                is_iql = method == "iql"
                tick = time.monotonic()
                check = checks["endpoints"][name] = {}
                model = frozen(name, c)
                ref = read(FIT / name / "run.json")
                before = check["state_sha256_before"] = learn.tensor_hash(model)
                need(before == ref["final_model_sha256"] and learn.tensor_hash(model.actor) ==
                     ref["final_actor_sha256"], "parameter identity")
                if is_iql:
                    check.update(bellman_max_abs_error=0., terminal_targets_checked=0)
                with torch.no_grad():
                    vals = forward(model, t, c, is_iql, check)
                summarize(name, vals, ret, groups, families, check)
                if is_iql:
                    need(check["terminal_targets_checked"] == 240, "terminal count")
                    rankings(name, common, d, vals, ret)
                    gradients(name, model, t, vals, groups, group11, check)
                check["state_sha256_after"] = learn.tensor_hash(model)
                need(check["state_sha256_after"] == before and all(p.grad is None for p in model.parameters()),
                     "parameter mutation or accumulated gradient")
                check["elapsed_seconds"] = time.monotonic()-tick
                resources()
                receipt()
    provenance["inputs_after"] = {k: digest(ROOT/k) for k in provenance["inputs_before"]}
    need(provenance["inputs_after"] == provenance["inputs_before"], "on-disk input drift")
    expected = dict(endpoint_loads=6, endpoint_rows=6*N, next_value_rows=3*N, objective_passes=66,
                    control_passes=3, gradient_rows=3*7*N, bc_gradient_rows=0, fresh_ids=0,
                    validation_inference_rows=0, final_bank_rows=0,
                    autograd_calls=3*(2*sum(math.ceil(groups[g].sum()/BATCH) for g in group11)+math.ceil(N/BATCH)))
    checks["expected_counts"] = expected
    need(counts == expected and not any(checks["forbidden_calls"].values()), "execution counters")
    resources()
    checks["status"] = "passed"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=False)
    signal.signal(signal.SIGALRM, watchdog)
    signal.setitimer(signal.ITIMER_REAL, .25, .25)
    try:
        execute()
    except BaseException as exc:
        checks.update(status="stopped", failure=repr(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        receipt()

