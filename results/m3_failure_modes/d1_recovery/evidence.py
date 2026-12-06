"""Read-only custody, observed per-arm consumption and diagnostic-only reconciliation."""

import csv
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / "artifacts/d1-temperature-v1"
ART = ROOT / "artifacts/d1-seed103-recovery-v1"
PRIOR = HERE.parent / "d1_scientific"
GATE = HERE.parent / "gate_d1"
ACCEPTED = "117944037def58215fe229d0b724fb2c1f6037dc"
MANIFEST = "f9617ea606d61f1838de3157aa629b0c4586162b969cb9b3953b4becb5bb27c6"
NATIVE = "1827824593021abfd1ea7c1cb87d7aa96897207869308a961a7a43e85794db85"
ARMS = ("auto", "auto_0.01")
STEPS = (0, 10240, 20480, 30720, 40960)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    # Atomic create-only publication, including interrupted jobs and status readback.
    temp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with temp.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(temp, p)
    finally:
        temp.unlink()


def custody():
    manifest = PRIOR / "artifact_manifest.csv"
    require(sha(manifest) == MANIFEST, "original manifest")
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    expected = {row["path"] for row in rows}
    found = {str(p.relative_to(ORIGINAL)) for p in ORIGINAL.rglob("*") if p.is_file()}
    require(len(expected) == len(rows) == 83 and found == expected, "original raw census")
    for row in rows:
        p = ORIGINAL / row["path"]
        require(
            p.resolve() == p and p.stat().st_size == int(row["bytes"]) and sha(p) == row["sha256"],
            str(p),
        )

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    files = (
        git("ls-tree", "-r", "--name-only", ACCEPTED, str(PRIOR.relative_to(ROOT)))
        .decode()
        .splitlines()
    )
    for f in files:
        require((ROOT / f).read_bytes() == git("show", ACCEPTED + ":" + f), f)
    require(sha(GATE / "registration.json") == NATIVE, "original D1 seal")
    return dict(
        raw_files=len(rows),
        raw_bytes=sum(int(r["bytes"]) for r in rows),
        published_files=len(files),
        original_manifest_sha256=MANIFEST,
        original_interruption_sha256=sha(PRIOR / "interruption_receipt.json"),
    )


def verify(seal):
    p = HERE / "registration.json"
    require(sha(p) == seal, "recovery seal")
    for key, h in read(p)["files"].items():
        require(sha(ROOT / key) == h, key)


def meter(p):
    b = p.read_bytes()
    # Each environment operation has a single, serial writer. An unmatched
    # trailing intent is possible only at the live edge or an abrupt stop.
    require(re.fullmatch(rb"(?:Rr|S[st])*(?:R|S)?", b) is not None, "journal sequence")
    resets, steps = b.count(b"r"), b.count(b"s") + b.count(b"t")
    return dict(
        resets=resets,
        steps=steps,
        terminals=b.count(b"t"),
        pending_reset=b.count(b"R") - resets,
        pending_step=b.count(b"S") - steps,
    )


def consumption(folder):
    result = {}
    for arm in ARMS:
        d = folder / f"103-{arm}"
        counts = {p.stem: meter(p) for p in sorted(d.glob("*.meter"))}
        training = folder / f"{arm}-training.meter"
        if training.exists():
            counts["training"] = meter(training)
        lengths = {}
        for name, size in (
            ("insertions.bin", 144),
            ("updates.f64", 120),
            ("minibatches.bin", 64 * 97),
        ):
            p = d / name
            n = p.stat().st_size if p.exists() else 0
            lengths[name] = dict(records=n // size, trailing_bytes=n % size)
        result[arm] = dict(journals=counts, witnesses=lengths)
    return result


def reconcile(folder, native_early):
    counts = consumption(folder)
    summary = {}
    # Original pairs are authenticated compact diagnostic data. Do not open former fresh ledgers.
    with (PRIOR / "partial_auc.csv").open() as f:
        gains = [float(r["gain_pp"]) for r in csv.DictReader(f)]
    require(gains == [8.75, 2.75], "original pair readback")
    for arm in ARMS:
        d = folder / f"103-{arm}"
        journals = counts[arm]["journals"]
        require(len(journals) == 7, "expected one training and six evaluation journals")
        train = journals["training"]
        require(
            train["steps"] == 40960 and train["pending_step"] == train["pending_reset"] == 0,
            "training debit",
        )
        for k, n in [("insertions.bin", 40960), ("updates.f64", 40448), ("minibatches.bin", 40448)]:
            require(counts[arm]["witnesses"][k] == dict(records=n, trailing_bytes=0), k)
        curve = []
        for step in STEPS:
            snap = d / f"snapshot-{step}.pt"
            require(sha(snap) == read(snap.with_suffix(".json"))["sha256"], "snapshot identity")
            for bank in (("diagnostic", "fresh") if step == 40960 else ("diagnostic",)):
                j = journals[f"snapshot-{step}.{bank}"]
                # Extract IDs and elapsed steps from fresh ledgers without decoding outcome labels.
                ledger = d / f"snapshot-{step}.{bank}.json"
                if bank == "diagnostic":
                    rows = read(ledger)
                    require(
                        all(o in ("goal", "save", "miss", "interception") for _, _, o in rows),
                        "diagnostic outcome",
                    )
                    pairs = [(i, n) for i, n, o in rows]
                    curve.append(sum(o != "goal" for _, _, o in rows))
                else:

                    pairs = [
                        (int(i), int(n))
                        for i, n in re.findall(
                            rb"\[\s*(950021\d{3}),\s*(\d+),", ledger.read_bytes()
                        )
                    ]
                start = 950020000 if bank == "diagnostic" else 950021000
                require(
                    [i for i, n in pairs] == list(range(start, start + 100))
                    and all(1 <= n <= 160 for i, n in pairs),
                    "bank",
                )
                require(
                    j
                    == dict(
                        resets=100,
                        steps=sum(n for i, n in pairs),
                        terminals=100,
                        pending_step=0,
                        pending_reset=0,
                    ),
                    "eval debit",
                )
        auc, decline = native_early(curve)
        summary[arm] = dict(curve=curve, auc_pp=auc, worst_decline_pp=decline)
    gains.append(summary[ARMS[1]]["auc_pp"] - summary[ARMS[0]]["auc_pp"])
    return dict(
        seed103=summary,
        paired_gains_pp=gains,
        mean_gain_pp=sum(gains) / 3,
        rescue=min(gains) > 0 and sum(gains) / 3 >= 5,
        per_arm_consumption=counts,
        original_102_intervention_fresh_and_final_isolation="unresolved",
        six_cell_fresh_assessment="incomplete",
    )
