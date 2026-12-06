"""Run safe notebook views from a clean clone. Accepted source and outputs stay read-only."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nbformat
from nbclient import NotebookClient

BASE = "27527610ce9f31cf62d5ba95ccd2f526e74a1114"
GUARD = """
from unittest.mock import patch
from football_rl.env import FootballEnv, Scenario
def blocked(*args, **kwargs):
    raise AssertionError('R6 static replay forbids enhanced simulator access and downloads')
for cls, method in [(FootballEnv,'__init__'), (FootballEnv,'reset'), (FootballEnv,'step'), (Scenario,'from_id')]:
    patch.object(cls, method, blocked).start()
patch('urllib.request.urlopen', blocked).start()
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def outputs(book):
    groups = [c.get("outputs", []) for c in book["cells"]]
    return digest(json.dumps(groups, sort_keys=True, separators=(",", ":")).encode())


def main(root, cache):
    out = root / "artifacts/r6-notebooks"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        rel = str(path.relative_to(root))
        original = subprocess.check_output(["git", "show", f"{BASE}:{rel}"], cwd=root)
        raw = path.read_bytes()
        identity = outputs(json.loads(raw))
        assert identity == outputs(json.loads(original))
        book = nbformat.reads(raw.decode(), as_version=4)
        code = {i: c for i, c in enumerate(book.cells) if c.cell_type == "code"}
        if path.name.startswith("01_"):
            selected = [1, 4]
            archived = json.loads((root / "results/m1_smoke.json").read_bytes())
            with (root / "results/m1_episodes.csv").open() as f:
                panel = [
                    r
                    for r in csv.DictReader(f)
                    if r["bank"] == "evaluation" and r["policy"] == "ppo"
                ]
            prevented = sum(r["outcome"] != "goal" for r in panel)
            assert (
                len(panel) == 128
                and prevented == 34
                and archived["actual_transitions"] == 4096
            )
            assert prevented / len(panel) == archived["evaluation"]["ppo"]["prevention"]
            with (root / "results/m1_episodes.csv").open() as f:
                ledger = list(csv.DictReader(f))
            for bank in ("development", "evaluation"):
                for policy, summary in archived[bank].items():
                    records = [
                        r for r in ledger if r["bank"] == bank and r["policy"] == policy
                    ]
                    assert sum(int(r["steps"]) for r in records) == summary["steps"]
                    assert (
                        len({r["scenario_id"] for r in records}) == summary["episodes"]
                    )
                    for label, event in [
                        ("goals", "goal"),
                        ("saves", "save"),
                        ("interceptions", "interception"),
                        ("misses", "miss"),
                        ("truncations", "truncated"),
                    ]:
                        assert (
                            sum(r["outcome"] == event for r in records)
                            == summary[label]
                        )
            replay = archived["replay"]
            assert any(
                int(r["scenario_id"]) == replay["scenario_id"]
                and int(r["steps"]) == replay["steps"]
                and r["outcome"] == replay["outcome"]
                for r in panel
            )
        elif path.name.startswith("02_m2"):
            selected = [i for i in code if i not in (10, 13)]
        elif path.name.startswith("05_"):
            selected = [1, 3, 4, 6, 7, 13, 15]
        else:
            selected = list(code)
        cells = [nbformat.v4.new_code_cell(GUARD)]
        for index in selected:
            if path.name.startswith("05_") and index == 3:
                cells.append(
                    nbformat.v4.new_code_cell(f"data_dir = Path({str(cache)!r})")
                )
            if path.name.startswith("05_") and index == 13:
                cells.append(
                    nbformat.v4.new_code_cell(
                        "sanity_summary=json.loads((repo/'results/m2_data_calibration.json').read_bytes())['development']"
                    )
                )
            code[index].metadata["r6_original_cell"] = index
            cells.append(code[index])
        book.cells = cells
        NotebookClient(
            book,
            timeout=600,
            kernel_name="football-r6",
            resources={"metadata": {"path": str(root)}},
        ).execute()
        nbformat.write(book, out / path.name)
        saved = nbformat.reads(raw.decode(), as_version=4)

        def payload(cell):
            return [
                {k: v for k, v in item.items() if k != "execution_count"}
                for item in cell.outputs
            ]

        equal, different = [], []
        for c in book.cells:
            if "r6_original_cell" in c.metadata:
                i = c.metadata["r6_original_cell"]
                (equal if payload(c) == payload(saved.cells[i]) else different).append(
                    i
                )
        rows.append(
            dict(
                notebook=path.name,
                source_sha256=digest(raw),
                accepted_output_sha256=identity,
                code_cells=selected,
                exact_regenerated_output_cells=equal,
                nonidentical_regenerated_output_cells=different,
                historical_output_cells=sum(
                    bool(c.get("outputs")) for c in json.loads(raw)["cells"]
                ),
                kernel="football-r6",
                simulator_calls=0,
            )
        )
        print(path.name, selected, "OK", flush=True)
    (out / "receipts.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(*[Path(p).resolve() for p in sys.argv[1:]])
