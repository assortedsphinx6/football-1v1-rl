"""Independent read-only projection from R7 debits, R3 witnesses and R2/R5 files."""

from collections import Counter
from dataclasses import asdict
import io
import json
import zipfile

import numpy as np
import torch

from football_rl.research.final_contract import Artifact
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


def online(outputs, inputs, root, cell, counts):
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
            identity["algorithm"] == method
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
            identity["plan"] == inputs["execution_plan"]["sha256"]
            and identity["rng_manifest"] == inputs["rng_manifest"]["sha256"],
            "snapshot scientific provenance",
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
    return json.loads(outputs["initialization.json"].read_bytes())
