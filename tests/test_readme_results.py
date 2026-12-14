"""
The first-screen result figures, the key results and the per-class, per-seed, bootstrap and
lesion-overlap tables of the README match the files under results/.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(path):
    return json.loads((ROOT / "results" / path).read_text(encoding="utf-8"))


def cells(section, first_cell):
    """Cells of the row that starts with first_cell, within one README section."""
    body = README.split(f"\n{section}\n", 1)[1].split("\n##", 1)[0]
    rows = [[c.strip().strip("*") for c in line.strip("|").split("|")]
            for line in body.splitlines() if line.startswith("|")]
    matches = [r for r in rows if r[0].startswith(first_cell)]
    assert len(matches) == 1, (section, first_cell, matches)
    return matches[0]


def numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+", text)]


def close(shown, value, digits):
    assert shown == pytest.approx(value, abs=0.5 * 10 ** -digits + 1e-9)


@pytest.mark.parametrize("seed", [42, 7, 123])
def test_per_seed_table(seed):
    run = load(f"seed_{seed}/results.json")
    row = cells("### Per-seed robustness", f"{seed}")
    close(float(row[1].strip("*")), run["tta_ensemble"]["test_bacc"], 4)
    close(float(row[2].strip("*")), run["clinical"]["test_bacc"], 4)
    close(float(row[3].strip("*")), run["clinical"]["bacc_malignant"], 4)
    close(float(row[4].strip("*")), run["clinical"]["per_class"]["MEL"]["sensitivity"], 3)
    close(float(row[5].strip("*")), run["clinical"]["per_class"]["AKIEC"]["sensitivity"], 3)


@pytest.mark.parametrize("cls", ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"])
def test_per_class_table(cls):
    values = load("seed_42/results.json")["clinical"]["per_class"][cls]
    row = cells("### Per-class metrics (seed 42, reference run)", f"{cls} (")
    close(float(row[1]), values["sensitivity"], 3)
    close(float(row[2]), values["specificity"], 3)


@pytest.mark.parametrize("label,key", [("Malignant BACC", "malignant"), ("Global BACC", "global")])
def test_bootstrap_table(label, key):
    summary = load("seed_42/bootstrap_summary.json")
    row = cells("### Statistical significance of the calibration gain", label)
    close(float(row[1]), summary["point_estimates"][f"{key}_bacc_argmax"], 4)
    close(float(row[2]), summary["point_estimates"][f"{key}_bacc_thresholds"], 4)
    delta, low, high = numbers(row[3])
    close(delta, summary[f"delta_{key}_bacc"]["mean"], 3)
    close(float(row[4].rstrip("%")), 100 * summary[f"delta_{key}_bacc"]["p_delta_gt_0"], 1)
    ci = summary[f"delta_{key}_bacc"]["ci95"]
    close(low, ci[0], len(str(low).split(".")[1]))
    close(high, ci[1], len(str(high).split(".")[1]))


@pytest.mark.parametrize("label,group", [
    ("All", "all"),
    ("No lesion-mate", "no_lesion_mate"),
    ("Lesion-mate in train", "lesion_mate"),
    ("Not checked", "no_lesion_id"),
])
def test_lesion_overlap_table(label, group):
    values = load("seed_42/lesion_overlap_summary.json")["groups"][group]
    row = cells("### The split is by image", label)
    assert int(row[1].replace(",", "")) == values["n"]
    close(float(row[2]), values["bacc_argmax"], 4)
    close(float(row[3]), values["bacc_thresholds"], 4)
    argmax, thresholds = numbers(row[4])
    close(argmax, values["malignant_argmax"], 4)
    close(thresholds, values["malignant_thresholds"], 4)


def test_headline_figures():
    summary = load("robustness_summary.json")["summary"]
    assert f"{summary['tta_bacc_mean']:.3f} ± {summary['tta_bacc_std']:.3f}" in README
    run = load("seed_42/results.json")
    row = cells("### Key results", "+ Clinical threshold calibration")
    close(float(row[1]), run["clinical"]["test_bacc"], 4)
    thresholds = load("seed_42/calibrated_thresholds.json")
    assert f"`θ_MEL = {thresholds['MEL']:.3f}`, `θ_AKIEC = {thresholds['AKIEC']:.3f}`" in README


def test_first_screen_and_key_results():
    run = load("seed_42/results.json")
    boot = load("seed_42/bootstrap_summary.json")["point_estimates"]
    summary = load("robustness_summary.json")["summary"]
    line = next(l for l in README.splitlines() if l.startswith("- **Classification.**"))
    assert f"Balanced accuracy of {run['clinical']['test_bacc']:.4f}" in line
    assert f"from {boot['malignant_bacc_argmax']:.4f} to {boot['malignant_bacc_thresholds']:.4f}" in line
    assert f"{summary['tta_bacc_mean']:.3f} ± {summary['tta_bacc_std']:.3f}" in line
    badge = f"-{summary['tta_bacc_mean']:.3f}_±_{summary['tta_bacc_std']:.3f}-"
    assert badge in next(l for l in README.splitlines() if l.startswith("![BACC]"))
    rows = {
        "Best individual model (ResNet-50)": run["models"]["resnet50"]["test_bacc"],
        "Weighted ensemble": run["ensemble"]["test_bacc"],
        "+ Test-Time Augmentation": run["tta_ensemble"]["test_bacc"],
    }
    for label, value in rows.items():
        close(float(cells("### Key results", label)[1]), value, 4)
    close(numbers(cells("### Key results", "+ Test-Time Augmentation")[2])[0],
          boot["malignant_bacc_argmax"], 4)
    calibrated = numbers(cells("### Key results", "+ Clinical threshold calibration")[2])
    close(calibrated[0], boot["malignant_bacc_thresholds"], 4)
    close(calibrated[1], boot["malignant_bacc_thresholds"] - boot["malignant_bacc_argmax"], 3)


def test_first_screen_attention_and_caveat():
    stats = load("attention/attention_stats.json")
    overlap = load("seed_42/lesion_overlap_summary.json")
    lines = README.splitlines()
    attention = next(l for l in lines if l.startswith("- **Attention.**"))
    energy = stats["all_masked"]["malignant_vs_benign"]["energy_prop"]["mean"]
    assert f"Over {stats['all_masked']['n']} test images" in attention
    assert (f"for malignant classes ({energy[0]:.3f}) than for benign ones ({energy[1]:.3f})"
            in attention)

    # "Both findings also hold without a shared lesion": reference map and the three backbones
    clean = overlap["groups"]["no_lesion_mate"]["n"]
    subset_claim = attention.split("Both findings also hold", 1)[1]
    assert subset_claim == (f" on the {clean} test images without a shared lesion, "
                            "for the reference map and the maps of the three backbones.")
    reference = stats["no_lesion_mate"]
    assert reference["n"] == clean
    assert reference["malignant_vs_benign"]["energy_prop"]["r_rb"] > 0
    assert reference["error_vs_correct_resnet50"]["MEL"]["r_rb"] < 0
    maps = load("attention_backbones/summary.json")
    for name in ("resnet50_layer4", "densenet121", "efficientnet_b3"):
        subset = maps[name]["no_lesion_mate"]
        assert subset["n"] == clean
        assert subset["malignant_vs_benign"]["r_rb"] > 0
        assert subset["MEL_error_vs_correct"]["r_rb"] < 0

    caveat = next(l for l in lines if l.startswith("- **Caveat.**"))
    share = 100 * overlap["test_with_lesion_mate"] / overlap["test_with_lesion_id"]
    assert f"{share:.0f}% of the HAM10000 test images share a lesion" in caveat
    assert f"on the {clean} test images without a shared lesion" in caveat
