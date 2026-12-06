"""Search available worktrees, historical evidence archives and ref tips for reserved integers."""

import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

from football_rl.offline_data import ROOT

candidates = (
    set(range(1990000000, 1990000016))
    | set(range(1990100000, 1990100600))
    | set(range(1990200000, 1990200200))
    | set(range(1990201000, 1990201100))
    | set(range(1990300000, 1990301000))
)
pattern = re.compile(rb"(?<![a-zA-Z0-9])1_?99[0-9_]{7,11}(?![a-zA-Z0-9])")
suffixes = (
    ".md",
    ".json",
    ".jsonl",
    ".csv",
    ".py",
    ".txt",
    ".yaml",
    ".yml",
    ".toml",
    ".ipynb",
    ".gz",
)
seen, hits = set(), []


def inspect(name, data):
    if name.endswith(".gz") and data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    digest = hashlib.sha256(data).digest()
    if digest in seen:
        return
    seen.add(digest)
    found = sorted(
        {int(x.replace(b"_", b"")) for x in pattern.findall(data)} & candidates
    )
    if found:
        hits.append([name, len(found), found[:12]])


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


refs = (
    git(
        "for-each-ref",
        "--format=%(refname) %(objectname)",
        "refs/heads",
        "refs/remotes",
    )
    .decode()
    .splitlines()
)
objects = {}
for ref in refs:
    name, sha = ref.split()
    for line in git("ls-tree", "-rlz", sha).split(b"\0"):
        if not line:
            continue
        meta, p = line.split(b"\t", 1)
        path = p.decode()
        if path.endswith(suffixes):
            objects.setdefault(meta.split()[2].decode(), name + ":" + path)
proc = subprocess.Popen(
    ["git", "cat-file", "--batch"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    cwd=ROOT,
)
for sha, name in objects.items():
    proc.stdin.write((sha + "\n").encode())
    proc.stdin.flush()
    size = int(proc.stdout.readline().split()[-1])
    inspect(name, proc.stdout.read(size))
    proc.stdout.read(1)
proc.stdin.close()
proc.wait()
files = archives = 0
for folder in ROOT.parent.iterdir():
    if folder == ROOT:
        continue
    if folder.is_dir() and (folder / ".git").exists():
        paths = [
            folder / p.decode()
            for p in subprocess.check_output(
                ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=folder
            ).split(b"\0")
            if p
        ]
        paths += list((folder / "artifacts").rglob("*"))
        paths += list((folder / "results").glob("*.zip"))
    elif folder.name == "backups":
        paths = list(folder.rglob("*"))
    elif folder.suffix == ".zip":
        paths = [folder]
    else:
        continue
    for p in paths:
        if not p.is_file() or any(
            i in p.parts for i in ("mpl", "jupyter", "ipython", "__pycache__")
        ):
            continue
        if p.name.endswith(suffixes):
            files += 1
            inspect(str(p.relative_to(ROOT.parent)), p.read_bytes())
        elif p.suffix == ".zip":
            archives += 1
            with zipfile.ZipFile(p) as z:
                for member in z.namelist():
                    if member.endswith(suffixes):
                        inspect(p.name + "/" + member, z.read(member))
print(
    json.dumps(
        dict(
            refs=refs,
            unique_ref_blobs=len(objects),
            local_metadata_files=files,
            archive_files=archives,
            unique_payloads=len(seen),
            candidate_hits=hits,
        ),
        indent=2,
    )
)
