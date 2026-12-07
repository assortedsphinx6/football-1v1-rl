"""Independently verify R5 dependent replays using only raw terminal records."""

from collections import Counter, defaultdict
from itertools import combinations
import json
import math

import schedule as q
from panel_readback import near, readlines


def verify():
    rows = q.events()
    job = "r5-ranking"
    (claim,) = [e for e in rows if e.get("job") == job and e["kind"] == "acquire"]
    (release,) = [
        e for e in rows if e.get("claim") == claim["claim"] and e["kind"] == "release"
    ]
    q.require(release["status"] == "finished", "incomplete")
    g = claim["grant"]
    r = g["reviewed_reservation"]
    (parent,) = [
        e for e in rows if e.get("job") == "joint-ranking" and e["kind"] == "verified"
    ]
    (producer,) = [
        e["grant"]["reviewed_reservation"]
        for e in rows
        if e.get("job") == "joint-ranking" and e["kind"] == "grant"
    ]
    producer_receipt = q.WORKSPACE / producer["checkout"] / producer["receipt_path"]
    mp = producer_receipt.parent / "raw/shared-prefix-manifest.json"
    q.require(
        q.digest(mp.read_bytes())
        == parent["manifest_sha256"]
        == r["prefix_replay"]["manifest_sha256"]
        and q.digest(producer_receipt.read_bytes())
        == r["prefix_replay"]["producer_receipt_sha256"],
        "producer custody",
    )
    path = q.WORKSPACE / r["checkout"] / r["receipt_path"]
    summary = q.read(path)
    for name, h in summary["file_hashes"].items():
        q.require(
            q.digest(q.safe_file(path.parent, name).read_bytes()) == h, "suffix custody"
        )
    sources = q.read(mp)["prefixes"]
    ledger = list(readlines(path.parent / "panel.jsonl"))
    count = defaultdict(Counter)
    cells = defaultdict(Counter)
    q.require(len(sources) == len(ledger) == 64, "prefix census")
    for saved, observed in zip(sources, ledger, strict=True):
        for k in ("sid", "phase", "opponent", "state_sha256"):
            q.require(saved[k] == observed[k], "parent binding")
        opp = saved["opponent"]
        cells[opp + "-prefix"].update(eval_resets=1, eval_steps=len(saved["commands"]))
        for cont, seq in observed["details"].items():
            values = []
            for i, (n, outcome) in enumerate(seq):
                q.require(
                    1 <= n <= 160
                    and outcome in ("interception", "save", "miss", "goal"),
                    "suffix terminal",
                )
                y = (-1 if outcome == "goal" else 1) * 0.99 ** (n - 1)
                near(y, observed["returns"][cont][i])
                values.append(y)
                cells[opp + "-suffix"].update(branch_restores=1, eval_steps=n)
            for model, scores in observed["q"].items():
                c = count[saved["phase"], cont, model]
                for i, j in combinations(range(4), 2):
                    v = values[i] - values[j]
                    d = scores[i] - scores[j]
                    if (
                        math.dist(observed["projected"][i], observed["projected"][j])
                        <= 1e-6
                    ):
                        category = "projected_duplicate"
                    elif abs(v) <= 1e-6:
                        category = "both_tie" if abs(d) <= 1e-6 else "return_tie"
                    elif abs(d) <= 1e-6:
                        category = "q_tie"
                    else:
                        category = "concordant" if v * d > 0 else "discordant"
                    c[category] += 1
    reported = q.read(path.parent / "statistics.json")
    q.require(len(count) == len(reported), "statistics census")
    for row in reported:
        c = count[row["phase"], row["continuation"], row["model"]]
        q.require(
            +c == +Counter(row["counts"])
            and row["informative_pairs"] == c["concordant"] + c["discordant"],
            "informative pair census",
        )
        if row["informative_pairs"]:
            near(row["concordance"], c["concordant"] / row["informative_pairs"])
    total = Counter()
    for cell, c in cells.items():
        for k, v in summary["cells"][cell].items():
            q.require(v == c[k], "cell exposure")
        total.update(c)
    q.require(
        all(total[k] == v for k, v in summary["actual"].items()), "global exposure"
    )
    return dict(
        job=job,
        source=r["source_commit"],
        reservation_sha256=g["reservation_sha256"],
        native_receipt_sha256=q.digest(path.read_bytes()),
        parent_manifest_sha256=parent["manifest_sha256"],
        scheduler_s=release["elapsed_s"],
        prefix_replays=total["eval_resets"],
        prefix_steps=sum(
            c["eval_steps"] for k, c in cells.items() if k.endswith("prefix")
        ),
        suffix_restores=total["branch_restores"],
        suffix_steps=sum(
            c["eval_steps"] for k, c in cells.items() if k.endswith("suffix")
        ),
        checked_statistics=len(reported),
        updates=0,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
