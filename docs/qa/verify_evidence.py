"""Read-only evidence checks from a full integration checkout. Python 3.11 + Git."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
FROZEN = "27527610ce9f31cf62d5ba95ccd2f526e74a1114"
QA = "32caee24565ff5152eae47e64d6c7dada22cabde"
GIT_URL = "https://github.com/assortedsphinx6/football-1v1-rl/"
M3 = "results/m3_failure_modes/"
FEINT = "results/reactive_feint_v1/"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def blob(commit, path):
    return git("cat-file", "blob", f"{commit}:{path}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_links():
    # Use the index itself as the pin registry.
    index = (ROOT / "docs/EVIDENCE.md").read_text(encoding="utf-8")
    pins = re.findall(re.escape(GIT_URL) + r"commit/([0-9a-f]{40})\)", index)
    require(len(set(pins)) == 12, "Expected twelve distinct checkpoints")
    for pin in pins:
        require(git("cat-file", "-t", pin).strip() == b"commit", pin)
    count = 0
    for kind, pin, path in re.findall(re.escape(GIT_URL) + r"(blob|tree)/([0-9a-f]{40})/([^#)]+)", index):
        require(git("cat-file", "-t", f"{pin}:{path}").strip().decode() == kind, path)
        count += 1
    print(f"{len(pins)} pinned commits and {count} indexed Git paths resolved")
    return {pin[:7]: pin for pin in pins}


def baseline():
    paths = git("ls-tree", "-r", "--name-only", FROZEN, "--", "results", "notebooks",
                "configs", "src", "pyproject.toml").decode().splitlines()
    qa_edits = {"results/m3_official/verify.py", "results/m3_final/verify.py",
                "results/m4_final/test_static.py", "notebooks/02_m2_readiness_archive.ipynb",
                "notebooks/05_data_calibration.ipynb"}
    for path in paths:
        actual = (ROOT / path).read_bytes()
        expected = blob(QA if path in qa_edits else FROZEN, path)
        require(actual == expected, f"Checkout differs: {path}")
        if path.endswith(".ipynb"):
            def outputs(data):
                return [c.get("outputs") for c in json.loads(data)["cells"] if c["cell_type"] == "code"]
            require(outputs(actual) == outputs(blob(FROZEN, path)), path)
    receipt = json.loads(blob(FROZEN, "results/m4_notebook/verification.json"))
    for path, expected in receipt["authenticated_input_sha256"].items():
        data = (ROOT / path).read_bytes()
        # Notebook 04 authenticates the CSV streams inside both gzip containers.
        if path.endswith("episodes.csv.gz"):
            data = gzip.decompress(data)
        require(digest(data) == expected, path)
    require(digest((ROOT / "notebooks/04_offline_learning.ipynb").read_bytes()) == receipt["sha256"],
            "Notebook 04 whole-file digest")
    print(f"{len(paths)} baseline files checked against frozen or accepted QA bytes, "
          "including notebook output sequences and notebook 04 receipt")


def manifests(pins):
    for short, folder in [("1dc8913", M3 + "d1_recovery_results"),
                          ("ec688b5", M3 + "c3_scientific"),
                          ("98ef930", M3 + "demo_init_scientific"),
                          ("fa18e7f", "results/learned_shot_accuracy/empirical")]:
        commit = pins[short]
        entries = blob(commit, folder + "/evidence.sha256").decode().splitlines()
        for row in entries:
            expected, name = row.split(maxsplit=1)
            require(digest(blob(commit, f"{folder}/{name}")) == expected, name)
        print(f"{short}: {len(entries)} publication hashes matched")


def archives(pins):
    commit = pins["98ef930"]
    folder = M3 + "demo_init_scientific/"
    rows = csv.DictReader(blob(commit, folder + "raw_inventory.csv").decode().splitlines())
    expected = {r["path"]: r["sha256"] for r in rows}
    with zipfile.ZipFile(io.BytesIO(blob(commit, folder + "native_evidence.zip"))) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) == 137 and
                set(names) == expected.keys() - {"mpl/fontlist-v390.json"}, "Hybrid inventory")
        for name in names:
            require(digest(archive.read(name)) == expected[name], name)
    for short in ["08e4280", "eb14022"]:
        commit = pins[short]
        seal = json.loads(blob(commit, FEINT + "section_7_seal.json"))
        for path, expected_hash in seal["sources_sha256"].items():
            require(digest(blob(commit, path)) == expected_hash, path)
    folder = FEINT + "section_7_owner/"
    receipt = json.loads(blob(commit, folder + "verification.json"))
    raw = blob(commit, folder + "section-7-evidence.tar.xz")
    require(digest(raw) == receipt["archive_sha256"], "Feint archive")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as archive:
        files = {Path(m.name).name: m for m in archive.getmembers() if m.isfile()}
        hashes = receipt["completion"]["file_sha256"]
        require(files.keys() == hashes.keys() | {"completed.json"}, "Feint members")
        require(json.load(archive.extractfile(files["completed.json"])) == receipt["completion"],
                "Feint completion receipt")
        for name, expected_hash in hashes.items():
            require(digest(archive.extractfile(files[name]).read()) == expected_hash, name)
    print("137 hybrid archive members, two feint source seals and six feint members verified")


if __name__ == "__main__":
    commits = check_links()
    baseline()
    manifests(commits)
    archives(commits)
