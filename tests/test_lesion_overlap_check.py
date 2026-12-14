"""
scripts/lesion_overlap_check.py reproduces the committed summary and rejects flags whose
images or labels do not match the audit records and the saved arrays.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "lesion_overlap_check.py"
COMMITTED = ROOT / "results" / "seed_42" / "lesion_overlap_summary.json"


def run(out, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--n-boot", "20", *extra],
        capture_output=True, text=True,
    )


def test_point_estimates_match_the_committed_summary(tmp_path):
    out = tmp_path / "summary.json"
    result = run(out)
    assert result.returncode == 0, result.stderr
    new, old = json.loads(out.read_text()), json.loads(COMMITTED.read_text())
    for group, values in old["groups"].items():
        for key, value in values.items():
            if not key.endswith("_ci"):
                assert np.isclose(new["groups"][group][key], value), (group, key)


def test_flags_with_mismatched_labels_are_rejected(tmp_path):
    flags = pd.read_csv(ROOT / "results" / "lesion_overlap" / "flags.csv")
    test = flags["split"] == "test"
    positions = flags.loc[test, "position"].to_numpy()
    flags.loc[test, "position"] = np.random.default_rng(0).permutation(positions)
    bad = tmp_path / "flags.csv"
    flags.to_csv(bad, index=False)
    result = run(tmp_path / "summary.json", "--flags", str(bad))
    assert result.returncode != 0
    assert "AssertionError" in result.stderr


def test_audit_image_missing_from_flags_is_rejected(tmp_path):
    records = ROOT / "results" / "attention" / "gradcam_segmentation_overlap.json"
    flags = pd.read_csv(ROOT / "results" / "lesion_overlap" / "flags.csv")
    first = json.loads(records.read_text())["records"][0]["id"]
    flags.loc[flags["image_id"] == first, "image_id"] = "ISIC_0000000"
    bad = tmp_path / "flags.csv"
    flags.to_csv(bad, index=False)
    result = run(tmp_path / "summary.json", "--flags", str(bad))
    assert result.returncode != 0
    assert "AssertionError" in result.stderr
