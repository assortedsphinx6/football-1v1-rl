"""Rebuild the registered summary from the completed ledgers. No simulator calls."""

import gzip
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from analysis import analyze
from plan import HERE, CFG


def numpy_scalar(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def main():
    directory = HERE / "evidence"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for stage in CFG["studies"]:
            name = stage + ".jsonl"
            (root / name).write_bytes(
                gzip.decompress((directory / (name + ".gz")).read_bytes())
            )
        summary = analyze(root)
    packed = (
        json.dumps(summary, indent=2, allow_nan=False, default=numpy_scalar) + "\n"
    ).encode()
    partial = (directory / "native-summary.partial").read_bytes()
    assert partial and packed.startswith(partial)
    sys.stdout.buffer.write(packed)


if __name__ == "__main__":
    main()
