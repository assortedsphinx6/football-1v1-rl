"""Reconcile each short-wave R7 cell maximum against its native counters."""

from collections import Counter, defaultdict
import json

import schedule as q
from panel_readback import readlines


def actual(job, root, record):
    path = root / record["receipt_path"]
    result = defaultdict(Counter)
    if job == "r4-cross":
        for panel in ("cross", "information"):
            for r in readlines(path / panel / "episodes.jsonl"):
                result[panel + "." + r["cell"]].update(
                    {"max_resets": 1, "max_transitions": r["steps"], r["opponent"]: 1}
                )
    elif job == "r3-strategy":
        for stage in ("geometry", "risk", "steering"):
            for r in readlines(path.parent / (stage + ".jsonl")):
                key = "/".join([stage, r["keeper"], r["aim"], r["arm"], r["timing"]])
                result[key].update(resets=1, transitions=r["steps"])
    elif job == "r5-offline":
        for f in q.read(path.parent / "fitset.json")["fits"]:
            result[f["id"]].update(
                adam_steps=sum(f["counters"].values()),
                extra_actor_draws=f["extra_rows"],
                native_minibatches=f["counters"]["actor"],
                native_row_draws=f["native_rows"],
            )
        with (path.parent / "assessment.jsonl").open() as ledger:
            for line in ledger:
                start = json.loads(line)
                end = json.loads(next(ledger))
                q.require(start == [end["cell"], end["sid"]], "unmatched assessment")
                result[end["cell"]].update(eval_resets=1, eval_steps=end["steps"])
    elif job == "r2-ppo":
        for cell in (path.parent / "raw").glob("*/*/cell.json"):
            seed, arm = cell.parent.parent.name, cell.parent.name
            native = q.read(cell)
            eval_n = sum(
                sum(1 for _ in readlines(f)) for f in cell.parent.glob("*-*.jsonl")
            )
            exposure = {
                k: native[k]
                for k in (
                    "train_steps",
                    "train_resets",
                    "eval_steps",
                    "native_rows",
                    "supervised_rows",
                    "supervised_updates",
                )
            }
            result[seed + "-" + arm].update(
                **exposure,
                joint_adam=native["native_adam"],
                rollouts=native["train_steps"] // 2048,
                eval_resets=eval_n,
            )
    elif job in ("r2-prefit", "joint-ranking"):
        native = q.read(path.parent / "raw/complete.json")
        for cell, counters in native["per_cell"].items():
            result[cell].update(counters)
    elif job == "r5-ranking":
        for cell, counters in q.read(path)["cells"].items():
            result[cell].update(counters)
            if cell.endswith("-suffix"):
                result[cell]["suffixes"] = counters["branch_restores"]
    else:
        raise ValueError("unknown job")
    return result


if __name__ == "__main__":
    out = {}
    events = q.events()
    for a in (e for e in events if e["kind"] == "acquire" and e["lane"] == "short"):
        job = a["job"]
        r = a["grant"]["reviewed_reservation"]
        (release,) = [
            e for e in events if e["kind"] == "release" and e["claim"] == a["claim"]
        ]
        q.require(
            release["status"] == "finished"
            or (
                job == "r3-strategy"
                and release["status"] == "failed"
                and release["exit_code"] == 1
            ),
            "incomplete study requires separate reconciliation",
        )
        measured = actual(job, q.WORKSPACE / r["checkout"], r)
        totals = Counter()
        caps = Counter()
        q.require(set(measured) == set(r["cells"]), "cell census " + job)
        for cell, limits in r["cells"].items():
            m = measured[cell]
            q.require(
                all(m[k] == 0 for k in set(m) - set(limits)),
                "unexpected positive counter",
            )
            for k, maximum in limits.items():
                q.require(0 <= m[k] <= maximum, f"exceeded {job}/{cell}/{k}")
                totals[k] += m[k]
                caps[k] += maximum
        out[job] = dict(
            status=release["status"],
            cells=len(measured),
            actual=dict(totals),
            maxima=dict(caps),
            worker_s=release["elapsed_s"],
            cap_s=r["cap_s"],
        )
    print(json.dumps(out, indent=2))
