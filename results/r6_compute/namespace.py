"""Audit R6 integer IDs, RNGs and explicit intervals in reachable Git and project evidence."""

import collections
import gzip
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
# Same physical training stream on each device; disjoint balanced evaluation panels.
RANGES = [(2000025000, 2000050000), (2000200064, 2000200128), (2000306111, 2000306113)]
EXT = {
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".py",
    ".toml",
    ".yaml",
    ".yml",
    ".tsv",
    ".log",
    ".ipynb",
    ".sh",
}
TOKEN = rb"(?<![\w.])\d[\d_]{6,13}(?![\w.])"
RANGE = re.compile(
    rb"(?:\[|range\(\s*)\s*(" + TOKEN + rb")\s*,\s*(" + TOKEN + rb")\s*[)\]]"
)
NUMBER = re.compile(TOKEN)


def intersect(a, b):
    return any(max(a, lo) < min(b, hi) for lo, hi in RANGES)


def main():
    cache = {}
    counts = collections.Counter()
    hits = collections.defaultdict(set)
    import hashlib

    def inspect(name, data, kind):
        counts[kind] += 1
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        key = hashlib.sha256(data).digest()
        if key not in cache:
            # Avoid interpreting figure or output image encodings as numeric allocations.
            if name.endswith(".ipynb"):
                n = json.loads(data)
                data = "\n".join(
                    "".join(c.get("source", [])) for c in n.get("cells", [])
                ).encode()
            candidates = set()
            for m in NUMBER.finditer(data):
                k = int(m[0])
                if intersect(k, k + 1):
                    candidates.add(str(k))
            for m in RANGE.finditer(data):
                a, b = map(int, m.groups())
                if intersect(a, b):
                    candidates.add(f"[{a},{b})")
            cache[key] = candidates
        if cache[key]:
            hits[name].update(cache[key])

    def wanted(name):
        return Path(name.removesuffix(".gz")).suffix in EXT

    def archive(data, name, depth=0):
        with zipfile.ZipFile(data) as z:
            for entry in z.infolist():
                n = entry.filename
                if "__MACOSX/" in n or Path(n).name.startswith("._") or entry.is_dir():
                    continue
                if wanted(n):
                    inspect(name + "!" + n, z.read(entry), "zip_members")
                elif n.endswith(".zip") and depth < 2:
                    archive(io.BytesIO(z.read(entry)), name + "!" + n, depth + 1)

    cmd = ["git", "rev-list", "--objects", "--all", "--reflog"]
    rows = subprocess.check_output(cmd, cwd=ROOT).splitlines()
    proc = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    for row in rows:
        if b" " not in row:
            continue
        oid, n = row.split(b" ", 1)
        name = os.fsdecode(n)
        if not wanted(name):
            continue
        proc.stdin.write(oid + b"\n")
        proc.stdin.flush()
        size = int(proc.stdout.readline().split()[-1])
        data = proc.stdout.read(size)
        proc.stdout.read(1)
        inspect("git:" + oid.decode() + "!" + name, data, "git_blobs")
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Git object read failed")
    for parent, dirs, files in os.walk(ROOT.parent):
        dirs[:] = [
            d
            for d in dirs
            if d
            not in {
                ".git",
                ".venv",
                "node_modules",
                "data",
                "__pycache__",
                ".pytest_cache",
                ".ipynb_checkpoints",
                "site-packages",
                "r6-preflight",
            }
        ]
        for fn in files:
            p = Path(parent) / fn
            if p.is_symlink() or fn.startswith("._") or not p.is_file():
                continue
            name = str(p.relative_to(ROOT.parent))
            if fn.endswith(".zip"):
                archive(p, name)
            elif wanted(fn):
                inspect(name, p.read_bytes(), "local_files")
    print(
        json.dumps(
            dict(
                ranges=RANGES,
                inspected=counts,
                distinct_texts=len(cache),
                matches={k: sorted(v) for k, v in sorted(hits.items())},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
