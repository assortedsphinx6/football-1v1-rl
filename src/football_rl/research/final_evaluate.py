"""One registered actor/version/bank. Keep core endpoints independent of optional panels."""

from dataclasses import asdict
import gzip

from .final_assessment import assignment, _record_assignment
from .final_contract import Artifact, Assessment
from .final_controllers import fixed, terminal_witness
from .final_data import read_json, reference, stage
from .final_readback import CustodyRoots
from .protocol import canonical, safe_path


def evaluate_cell(name, spec, *, factory, run, root):
    inputs = {k: Artifact(**v) for k, v in spec["inputs"].items()}
    binding = read_json(root, inputs["binding"])
    plan = read_json(root, inputs["plan"])
    if (
        plan["cell"] != name
        or run._spec["inputs"].get(inputs["plan"].path) != inputs["plan"].sha256
    ):
        raise ValueError("Unregistered evaluation plan")
    cases = [Assessment(**case) for case in spec["cases"]]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Empty or duplicate assessment assignments")
    actor = cases[0].actor
    root_policy = CustodyRoots(root, root, root, root)
    folder = safe_path(root, spec["receipt_path"]).parent
    refs = {k: v for k, v in inputs.items() if k not in ("config", "driver")}
    cursor = iter([assignment(case, binding) for case in cases])
    with stage(root, folder, plan, run, refs) as outputs:
        learned = None
        if not actor.startswith("heuristic."):
            algorithm = actor.split(".")[1 if actor.startswith("historical.") else 0]
            learned = root_policy.load(
                inputs["actor"], algorithm=algorithm, device="cpu", actor=actor
            )
        env = factory(spec["version"], assignment=cursor.__next__)
        try:
            with (
                (folder / "rows.jsonl").open("xb") as rows,
                gzip.open(
                    folder / "terminals.jsonl.gz", "xb", compresslevel=1
                ) as terminals,
            ):
                for case in cases:
                    if (
                        case.actor != actor
                        or binding["policies"][f"{actor}@{case.checkpoint}"]
                        != inputs["actor"].sha256
                    ):
                        raise ValueError("Assessment policy identity")
                    episode = assignment(case, binding)
                    key = episode.key("policy_action")
                    policy = learned or fixed(
                        actor.removeprefix("heuristic."), policy_key=key
                    )

                    def retain(actual, info):
                        terminals.write(
                            canonical(dict(case=asdict(actual), info=info)) + b"\n"
                        )

                    row = _record_assignment(
                        case,
                        binding,
                        env,
                        policy,
                        rush=fixed("rush", policy_key=key),
                        terminal_witness=terminal_witness,
                        retain=retain,
                    )
                    rows.write(canonical(row) + b"\n")
            for k, path in (
                ("rows", "rows.jsonl"),
                ("terminals", "terminals.jsonl.gz"),
            ):
                outputs[k] = asdict(reference(root, folder / path))
        finally:
            env.close()
    return reference(root, folder / "receipt.json")
