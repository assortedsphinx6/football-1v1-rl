"""Independent read-only projection from R7 debits, R3 witnesses and R2/R5 files."""

from collections import Counter
from dataclasses import asdict
import hashlib
import io
import json
import zipfile

import numpy as np
import torch

from football_rl.research.final_contract import Artifact
from football_rl.research.benchmark import sha
from football_rl.research.protocol import canonical, digest, integer
from football_rl.offline_learning import array_hash
from .claims import require


def jsonlines(path):
    with path.open("rb") as stream:
        for raw in stream:
            require(raw.endswith(b"\n"), "partial journal line")
            yield json.loads(raw)


def usage(path, cell, counters, finished):
    confirmed = Counter(dict.fromkeys(counters, 0))
    pending = None
    for row in jsonlines(path):
        k = row["event"]
        op = (row["cell"], row["counts"])
        require(
            isinstance(op[1], dict) and op[1] and set(op[1]) <= set(counters),
            "unknown native debit",
        )
        for n in op[1].values():
            integer(n, 1)
        if k == "begin":
            require(pending is None, "nested debit")
            pending = op
        else:
            require(k == "completed" and pending == op, "unmatched native debit")
            if cell == row["cell"]:
                confirmed.update(row["counts"])
            pending = None
    require(not finished or pending is None, "unfinished journal")
    if pending and pending[0] == cell:
        confirmed["attempted_resets"] += pending[1].get("attempted_resets", 0)
    return confirmed


def factory_events(path, cell, assignments, schedule, counts, finished):
    cursor = successful = terminal = 0
    pending = active = False
    for row in jsonlines(path):
        require(row["cell"] == cell, "mixed factory journals")
        event = row["event"]
        if event == "assigned":
            require(
                not pending and not active and cursor < len(assignments),
                "unexpected assigned reset",
            )
            pending = True
            require(
                row["episode"] == digest(canonical(asdict(assignments[cursor]))),
                "assigned episode",
            )
            cursor += 1
        elif event == "reset":
            require(pending, "unassigned reset")
            w = row["witness"]
            ep = assignments[cursor - 1]
            require(
                w["episode"] == asdict(ep)
                and w["scenario_sha256"]
                == digest(canonical(w["scenario"]))
                == schedule[cursor - 1]["latent_sha256"]
                and w["shot_key"] == ep.key("episode_shot")
                and w["policy_key"] == ep.key("policy_action"),
                "native reset, latent or RNG mismatch",
            )
            successful += 1
            active = True
            pending = False
        elif event == "terminal":
            require(active, "unexpected terminal")
            terminal += 1
            active = False
        elif event == "failed":
            require(not finished, "failed native call in successful receipt")
        else:
            raise ValueError("unknown factory event")
    require(
        terminal == counts["completed_episodes"]
        and successful <= cursor <= counts["attempted_resets"],
        "native reset census",
    )
    if finished:
        require(
            successful == cursor == counts["attempted_resets"] and not pending,
            "missing reset witness",
        )
    return int(active)


def adam_clock(opt):
    params = [i for group in opt["param_groups"] for i in group["params"]]
    require(set(opt["state"]) <= set(params), "unexpected optimizer parameter")
    clocks = set()
    for state in opt["state"].values():
        x = state["step"].item()
        require(float(x).is_integer() and x >= 0, "invalid Adam clock")
        clocks.add(int(x))
    require(len(clocks) <= 1, "divergent Adam clocks")
    return next(iter(clocks), 0)


def tensors_sha(state):
    return array_hash({k: t.detach().cpu().numpy() for k, t in state.items()})


def role_hashes(method, initial):
    """Use the complete pre-treatment role, including scale, targets and value."""

    def combine(source, names):
        return digest(canonical({n: sha(source[n]) for n in names}))

    if method in ("bc", "iql"):
        result = {"actor_init": sha(initial["actor"])}
        if method == "iql":
            result["critic_init"] = combine(initial, ("critics", "value", "targets"))
        return result
    before = initial["before"]
    return {
        "actor_init": combine(before, ("actor_mean", "scale_parameters")),
        "critic_init": combine(
            before,
            (
                ("critic", "target_critic", "temperature")
                if method == "sac"
                else ("critic",)
            ),
        ),
    }


def offline_stream(report, inputs, root):
    from football_rl import offline_learning
    from football_rl.offline_data import config

    view = json.loads(
        Artifact(**inputs["dataset_view"]).verified_path(root).read_bytes()
    )
    manifest = json.loads(
        Artifact(**view["collection"]).verified_path(root).read_bytes()
    )
    episodes = manifest["episodes"]
    dtype = np.dtype([tuple(v) for v in manifest["row_dtype"]])
    data = Artifact(**manifest["data"]).verified_path(root)
    require(not dtype.hasobject and dtype.itemsize > 0, "invalid dataset dtype")
    raw = np.memmap(data, dtype=dtype, mode="r")
    offsets = np.cumsum([0] + [e["length"] for e in episodes])
    require(offsets[-1] == len(raw), "dataset length")
    indices = [i for i in view["episodes"] if episodes[i]["split"] == "train"]
    require(
        len(set(indices)) == len(indices)
        and all(0 <= i < len(episodes) for i in indices),
        "training view episode identity",
    )
    training = np.concatenate([raw[offsets[i] : offsets[i + 1]] for i in indices])
    arrays = {
        n: np.ascontiguousarray(training[n], dtype=dtype[n].base) for n in dtype.names
    }
    require(
        array_hash(arrays)
        == report["expanded_training_sha256"]
        == view["splits"]["train"]["expanded_sha256"],
        "expanded training view",
    )
    _, inverse, freq = np.unique(
        training["episode"], return_counts=True, return_inverse=True
    )
    improved = view["recipe"] == "improved"
    require(
        view["recipe"] == report["recipe"] and view["version"] == report["version"],
        "selected recipe",
    )
    p = (
        1.0 / (len(freq) * freq[inverse])
        if improved
        else np.full(len(training), 1.0 / len(training))
    )
    require(
        array_hash({"p": p}) == view["probabilities_sha256"], "sampling probabilities"
    )
    rng = np.random.default_rng(report["seeds"]["offline_row"])
    require(rng.bit_generator.state == report["initial_row_rng"], "initial sampler")
    stream = hashlib.sha256()
    require(
        len(report["batch_indices_sha256"]) == report["batches"], "batch stream length"
    )
    for expected in report["batch_indices_sha256"]:
        rows = (
            rng.choice(len(training), 128, replace=True, p=p if improved else None)
            .astype("<i8")
            .tobytes()
        )
        require(digest(rows) == expected, "actual sampled indices")
        stream.update(rows)
    require(
        stream.hexdigest() == report["row_indices_sha256"]
        and rng.bit_generator.state == report["final_row_rng"],
        "sampling stream",
    )
    # Seeded construction only. No optimizer call, environment or dataset fitting.
    seeds = report["seeds"]
    with torch.random.fork_rng(devices=[]):
        model = offline_learning.Learner(
            report["fit"]["algorithm"],
            seeds["actor_init"],
            dict(
                config()["learning"],
                critic_seed_base=seeds["critic_init"] - seeds["actor_init"],
            ),
        )
        names = (
            ("actor",)
            if report["fit"]["algorithm"] == "bc"
            else ("actor", "critics", "value", "targets")
        )
        require(
            {n: offline_learning.tensor_hash(getattr(model, n)) for n in names}
            == report["initial"],
            "native seeded initialization",
        )


def offline(outputs, inputs, root, cell, counts):
    payload = torch.load(outputs["checkpoint"], weights_only=True, map_location="cpu")
    report = json.loads(outputs["fit"].read_bytes())
    fit = report["fit"]
    method = cell["algorithm"]
    require(
        payload["schema"] == "football-final-offline-checkpoint/v1"
        and payload["fit"] == fit
        and payload["method"] == fit["algorithm"] == method
        and fit["condition"] == cell["condition"]
        and fit["block"] == cell["block"],
        "native offline fit identity",
    )
    require(
        report["environment_calls"] == 0
        and report["checkpoint"]
        == asdict(
            Artifact(
                str(outputs["checkpoint"].relative_to(root).as_posix()),
                digest(outputs["checkpoint"].read_bytes()),
            )
        ),
        "offline endpoint custody",
    )
    for name in ("dataset_view", "execution_plan", "environment_seal", "rng_manifest"):
        require(fit[name] == inputs[name], "native offline input " + name)
    require(
        payload["model_sha256"]
        == report["model_sha256"]
        == tensors_sha(payload["state"]),
        "native model tensors",
    )
    roles = {"actor": "actor_updates"}
    if method == "iql":
        roles.update(value="value_updates", joint_critics="joint_critic_updates")
    require(set(payload["optimizers"]) == set(roles), "optimizer roles")
    for key, role in roles.items():
        require(
            adam_clock(payload["optimizers"][key]) == counts[role] == report["batches"],
            "offline native clock",
        )
    require(
        report["rows"] == counts["offline_rows"] == 128 * report["batches"],
        "offline minibatches",
    )
    manifest = json.loads(
        Artifact(**inputs["rng_manifest"]).verified_path(root).read_bytes()
    )
    seeds = manifest["blocks"][fit["block"]]
    require(
        report["seeds"] == seeds
        and len(set(seeds.values())) == len(seeds)
        and report["final_row_rng"] == payload["row_rng"],
        "offline RNG roles",
    )
    if cell.get("fixture_clock_only") is not True:
        offline_stream(report, inputs, root)
    return report["initial"]


def collection(outputs, inputs, root, schedule):
    manifest = json.loads(outputs["collection"].read_bytes())
    rows = Artifact(**manifest["data"]).verified_path(root)
    require(
        manifest["plan"] == inputs["plan"]
        and manifest["assignment"] == inputs["assignment"],
        "collection inputs",
    )
    dtype = np.dtype([tuple(v) for v in manifest["row_dtype"]])
    require(not dtype.hasobject and dtype.itemsize > 0, "invalid native dtype")
    n = 0
    with rows.open("rb") as f:
        for index, (row, assigned) in enumerate(
            zip(manifest["episodes"], schedule, strict=True)
        ):
            size = row["length"]
            integer(size, 1)
            require(
                size <= 160
                and row["episode"]["physical_id"] == assigned["physical_id"]
                and row["episode"]["occurrence"] == assigned["occurrence"]
                and row["controller"] == assigned["controller"]
                and row["reset_seal"] == assigned["latent_sha256"],
                "collection assignment",
            )
            raw = f.read(size * dtype.itemsize)
            require(
                len(raw) == size * dtype.itemsize
                and digest(canonical(row["witness"]) + b"\n" + raw)
                == row["raw_sha256"],
                "expanded collection member",
            )
            arr = np.frombuffer(raw, dtype=dtype)
            require(
                (arr["episode"] == index).all()
                and np.array_equal(arr["step"], np.arange(size))
                and not (arr["terminated"][:-1] | arr["truncated"][:-1]).any()
                and arr["terminated"][-1] != arr["truncated"][-1]
                and np.array_equal(arr["next_obs"][:-1], arr["obs"][1:]),
                "collection successor or closure",
            )
            n += size
        require(not f.read(1), "trailing collection bytes")
    return n


def online(outputs, inputs, root, cell, counts, source):
    method = cell["algorithm"]
    checkpoints = sorted(
        (
            json.loads(p.read_bytes())
            for name, p in outputs.items()
            if name.startswith("checkpoint-") and name.endswith(".json")
        ),
        key=lambda d: d["train_steps"],
    )
    require(
        checkpoints and [c["train_steps"] for c in checkpoints] == cell["snapshots"],
        "registered snapshot set",
    )
    for ck in checkpoints:
        dose = ck["train_steps"]
        identity = ck["identity"]
        require(
            identity["source"] == source
            and identity["native_config"] == inputs["config"]["sha256"]
            and identity["version"] == cell["version"]
            and identity["view"] == inputs.get("dataset_view", {}).get("sha256")
            and identity["algorithm"] == method
            and identity["condition"] == cell["condition"]
            and identity["block"] == cell["block"]
            and identity["dose"] == dose,
            "native online cell identity",
        )
        ref = Artifact(**ck["actor"])
        require(
            ref.verified_path(root) == outputs[f"actor-{dose}.zip"],
            "native actor bytes",
        )
        with zipfile.ZipFile(outputs[f"actor-{dose}.zip"]) as z:
            saved = json.loads(z.read("data"))
            require(
                saved["final_online_identity"] == identity
                and saved["num_timesteps"] == dose,
                "native SB3 identity or dose",
            )
            roles = (
                {"policy.optimizer.pth": "ppo_joint_updates"}
                if method == "ppo"
                else {
                    "actor.optimizer.pth": "actor_updates",
                    "critic.optimizer.pth": "joint_critic_updates",
                    "ent_coef_optimizer.pth": "temperature_updates",
                }
            )
            for name, role in roles.items():
                clock = adam_clock(
                    torch.load(
                        io.BytesIO(z.read(name)), map_location="cpu", weights_only=True
                    )
                )
                require(
                    clock == ck["native_optimizer_clocks"][role],
                    "native snapshot optimizer",
                )
        require(
            identity["plan"] == inputs["plan"]["sha256"]
            and identity["rng_manifest"] == inputs["rng_manifest"]["sha256"],
            "snapshot scientific provenance",
        )
        require(
            ck["native_rows"]
            == (
                ck["native_optimizer_clocks"]["ppo_joint_updates"] * 256
                if method == "ppo"
                else ck["native_optimizer_clocks"]["actor_updates"] * 64
            ),
            "native minibatch row exposure",
        )
    last = checkpoints[-1]
    require(
        all(
            last[k] == counts[k]
            for k in (
                "train_steps",
                "attempted_resets",
                "completed_episodes",
                "open_training_episodes",
            )
        )
        and all(
            last["native_optimizer_clocks"][k] == counts[k] for k in roles.values()
        ),
        "final offline/online census",
    )
    ended = list(jsonlines(outputs["episodes.jsonl"]))
    terminals = [e for e in ended if "terminated" in e]
    require(
        len(terminals) == counts["completed_episodes"]
        and sum(e["steps"] for e in terminals) + last["unfinished_steps"]
        == counts["train_steps"],
        "terminal ledger and final partial",
    )
    init = json.loads(outputs["initialization.json"].read_bytes())
    supervised = counts["supervised_updates"]
    require(
        init["after"]["supervised_updates"] == supervised
        and init["after"]["supervised_rows"] == 128 * supervised,
        "prefit dose",
    )
    before, after = init["before"], init["after"]
    protected = ["critic", "scale_parameters", "native_optimizer", "native_rng"] + (
        ["target_critic", "temperature", "replay"]
        if method == "sac"
        else ["scale_outputs"]
    )
    require(
        all(before[k] == after[k] for k in protected)
        and (before["actor_mean"] != after["actor_mean"]) == bool(supervised),
        "prefit treatment parity",
    )
    require(
        init["rng"] == inputs["rng_manifest"]
        and init["view"] == inputs.get("dataset_view", {}).get("sha256"),
        "initialization custody",
    )
    require(
        all(after[k] == v for k, v in checkpoints[0]["identity"]["witness"].items()),
        "post-prefit witness differs from saved snapshot",
    )
    if supervised:
        require(
            adam_clock(
                torch.load(
                    outputs["prefit-adam.pt"], weights_only=True, map_location="cpu"
                )
            )
            == supervised,
            "separate prefit Adam clock",
        )
    with zipfile.ZipFile(outputs["actor-0.zip"]) as archive:
        params = torch.load(
            io.BytesIO(archive.read("policy.pth")),
            map_location="cpu",
            weights_only=True,
        )

    def tensor_digest(t):
        x = t.detach().cpu().contiguous().numpy()
        return digest(canonical(["array", x.dtype.str, list(x.shape)]) + x.tobytes())

    require(
        {name: tensor_digest(t) for name, t in params.items()} == after["tensors"],
        "zero-step snapshot tensors",
    )
    raw_initial = torch.load(
        outputs["initial-native.pt"], map_location="cpu", weights_only=True
    )
    require(
        {k: tensor_digest(t) for k, t in raw_initial["policy"].items()}
        == before["tensors"],
        "raw pre-treatment initialization",
    )
    require(
        set(raw_initial["optimizers"]) == set(roles.values())
        and all(adam_clock(o) == 0 for o in raw_initial["optimizers"].values()),
        "pre-treatment optimizer state",
    )
    if method == "sac":
        require(
            tensor_digest(raw_initial["temperature"]) == before["temperature"],
            "initial SAC temperature",
        )
    rng = json.loads(
        Artifact(**inputs["rng_manifest"]).verified_path(root).read_bytes()
    )
    require(
        rng["seeds"]["actor_init"] == last["identity"]["actor_init"]
        and len(set(rng["seeds"].values())) == len(rng["seeds"]),
        "registered online seeds",
    )
    require(
        rng["shot_domain"] == cell["domains"]["episode_shot"]
        and rng["policy_domain"] == cell["domains"]["policy_action"],
        "registered episode RNG domains",
    )
    groups = (
        (
            ("actor_mean", ("actor.latent_pi.", "actor.mu.")),
            ("scale_parameters", ("actor.log_std.",)),
            ("critic", ("critic.",)),
            ("target_critic", ("critic_target.",)),
        )
        if method == "sac"
        else (
            ("actor_mean", ("mlp_extractor.policy_net.", "action_net.")),
            ("scale_parameters", ("log_std",)),
            ("critic", ("mlp_extractor.value_net.", "value_net.")),
        )
    )
    for key, prefixes in groups:
        items = sorted(
            (name, t)
            for name, t in raw_initial["policy"].items()
            if name.startswith(prefixes)
        )
        h = hashlib.sha256(b"{")
        for name, t in items:
            x = t.detach().cpu().contiguous().numpy()
            h.update(
                canonical(name)
                + b"\n"
                + canonical(["array", x.dtype.str, list(x.shape)])
                + x.tobytes()
            )
        h.update(b"}")
        require(items and h.hexdigest() == before[key], "initial named tensor group")
    require(
        set(before["tensors"]) == set(after["tensors"])
        and all(
            before["tensors"][k] == v
            for k, v in after["tensors"].items()
            if k not in init["trainable"] or not supervised
        ),
        "paired prefit tensors",
    )
    return init
