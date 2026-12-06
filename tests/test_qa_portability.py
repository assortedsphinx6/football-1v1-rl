"""Bounded checkout, notebook output and fail-closed provenance regressions."""
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import pytest

from football_rl.offline_data import ROOT
from football_rl.qa.m4 import check_alias


def test_autocrlf_checkout_preserves_every_git_blob(tmp_path):
    # Use a real checkout from the commit under test, including on Git for Windows.
    checkout = tmp_path / "clone"
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", "--local",
                    "--no-tags", "--single-branch", str(ROOT), str(checkout)], check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "-c", "core.autocrlf=true", "checkout", "--quiet", "--detach", head],
                   cwd=checkout, check=True)
    index = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=checkout)
    for entry in index.split(b"\0")[:-1]:
        metadata, path = entry.split(b"\t", 1)
        payload = (checkout / path.decode("utf-8")).read_bytes()
        object_id = sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        assert object_id == metadata.split()[1].decode(), path


def test_calibration_output_cell(tmp_path):
    source = ROOT / "results/m2_data_calibration.json"
    original = tmp_path / "results" / source.name
    original.parent.mkdir()
    original.write_bytes(source.read_bytes())
    manifest = json.loads(original.read_bytes())
    runtime = dict(manifest["environment"], platform="QA fixture")
    inputs = dict(repo=tmp_path, calibration_environment=runtime, statsbomb_summary=manifest["statsbomb"],
                  metrica_summary=manifest["metrica"], sanity_summary=manifest["development"],
                  proposed_pitch=manifest["recommendation"]["pitch"],
                  parameter_decisions=manifest["recommendation"]["parameter_evidence"],
                  calibration_started=perf_counter(), perf_counter=perf_counter)
    notebook = json.loads((ROOT / "notebooks/05_data_calibration.ipynb").read_bytes())
    cell = "".join(notebook["cells"][-1]["source"])
    for _ in range(2):
        exec(cell, inputs)
    assert original.read_bytes() == source.read_bytes()
    runs = list((tmp_path / "artifacts/calibration").iterdir())
    assert len(runs) == 2
    for run in runs:
        payload = (run / source.name).read_bytes()
        assert b"\r" not in payload
        comparison = json.loads((run / "comparison.json").read_bytes())
        assert comparison["committed_sha256"] == sha256(original.read_bytes()).hexdigest()
        assert comparison["reproduction_sha256"] == sha256(payload).hexdigest()
        assert comparison["differences"] == [
            {"path": ["environment", "platform"], "committed": manifest["environment"]["platform"],
             "reproduction": runtime["platform"]}
        ]


def test_private_checkpoint_cannot_mask_corruption(tmp_path):
    name = "artifacts/m4-mixed-paired-v1/official-fits-01/bc-s0/checkpoint.pt"
    archived = tmp_path / "results/m4_fits/bc-s0/checkpoint.pt"
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"checkpoint")
    expected = sha256(archived.read_bytes()).hexdigest()
    check_alias(tmp_path, name, expected)
    private = tmp_path / name
    private.parent.mkdir(parents=True)
    private.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_alias(tmp_path, name, expected)
    private.write_bytes(archived.read_bytes())
    archived.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_alias(tmp_path, name, expected)


def test_m3_numerical_comparison_preserves_exact_mode_and_identifiers(tmp_path):
    from football_rl.qa.m3_tables import compare_csv

    path = tmp_path / "paired_scenarios.csv"
    archived = tmp_path / "original.csv"
    header = "policy,reference,opponent,delta_pp,lower95_pp,upper95_pp\n"
    archived.write_text(header + "bc,ppo,iid,1.0,-1.0,3.0\n")
    path.write_text(header + "bc,ppo,iid,1.0000000000000002,-1.0,3.0\n")
    assert compare_csv(path, archived, True)[0] == 1
    with pytest.raises(ValueError, match="column 4"):
        compare_csv(path, archived, False)
    path.write_text(header + "bc,ppo,iid,1.1,-1.0,3.0\n")
    with pytest.raises(ValueError, match="column 4"):
        compare_csv(path, archived, True)
    path.write_text(header + "bc,sac,iid,1.0,-1.0,3.0\n")
    with pytest.raises(ValueError, match="column 2"):
        compare_csv(path, archived, True)
