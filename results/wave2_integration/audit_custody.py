"""Scan the verified first-wave restoration for the proposed physical and RNG blocks."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import zipfile

from results.r6_compute import namespace


def audit(restored, ranges):
    seen, objects, stores, hits = set(), set(), [], []
    counts = dict(texts=0, archive_members=0, git_blobs=0)

    def check(name, data):
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        h = hashlib.sha256(data).digest()
        if h in seen:
            return
        seen.add(h)
        if name.endswith(".ipynb"):
            data = "\n".join(
                "".join(c.get("source", [])) for c in json.loads(data)["cells"]
            ).encode()
        for expression in (namespace.NUMBER, namespace.RANGE):
            for m in expression.finditer(data):
                if m.lastindex:
                    lo, hi = map(int, m.groups())
                else:
                    lo = int(m[0])
                    hi = lo + 1
                if any(max(lo, a) < min(hi, b) for a, b in ranges):
                    hits.append([name, lo, hi])
        counts["texts"] += 1

    def wanted(name):
        return Path(name.removesuffix(".gz")).suffix in namespace.EXT

    def inspect(name, stream):
        if wanted(name):
            check(name, stream.read())
        elif name.endswith(".zip"):
            with zipfile.ZipFile(stream) as archive:
                for member in archive.infolist():
                    if member.is_dir() or Path(member.filename).name.startswith("._"):
                        continue
                    if wanted(member.filename) or member.filename.endswith(".zip"):
                        counts["archive_members"] += 1
                        inspect(member.filename, io.BytesIO(archive.read(member)))
        elif name.endswith((".tar.xz", ".tar.gz")):
            with tarfile.open(fileobj=stream, mode="r|*") as archive:
                for member in archive:
                    if member.isfile() and wanted(member.name):
                        counts["archive_members"] += 1
                        check(member.name, archive.extractfile(member).read())

    for parent, dirs, names in os.walk(restored):
        p = Path(parent)
        if ".git" in dirs:
            stores.append(p / ".git")
        dirs[:] = [
            d
            for d in dirs
            if d not in (".git", ".venv", "__pycache__", "site-packages")
        ]
        for name in names:
            if not name.startswith("._") and (
                wanted(name) or name.endswith((".zip", ".tar.xz", ".tar.gz"))
            ):
                with (p / name).open("rb") as f:
                    inspect(str((p / name).relative_to(restored)), f)
    for gitdir in sorted(stores):
        git = ["git", "--git-dir", str(gitdir)]
        rows = subprocess.check_output(
            [*git, "rev-list", "--all", "--reflog", "--objects"]
        ).splitlines()
        for line in rows:
            oid, _, raw = line.partition(b" ")
            name = os.fsdecode(raw)
            if oid in objects or not wanted(name):
                continue
            objects.add(oid)
            check(name, subprocess.check_output([*git, "cat-file", "blob", oid]))
            counts["git_blobs"] += 1
    return dict(counts=counts, git_stores=len(stores), hits=hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restored", type=Path)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("namespaces.json").read_bytes())
    report = audit(args.restored.resolve(), config["namespace_audit"]["ranges"])
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["hits"]))
