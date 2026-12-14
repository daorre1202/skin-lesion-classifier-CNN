"""
Importing CodigoTFG_DanielOrtiz.py runs its configuration block (environment detection,
global seeds, printed paths), so these tests compile only the functions under test and
check them against the package.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from skin_classifier.inference import calibration
from skin_classifier.utils import metrics

CLASSES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
SCRIPT = Path(__file__).resolve().parents[1] / "CodigoTFG_DanielOrtiz.py"
FUNCTIONS = {"calibrate_threshold", "apply_clinical_thresholds", "compute_per_class_metrics",
             "evaluate"}


def script_functions():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
    assert {n.name for n in defs} == FUNCTIONS
    ns = {"np": np, "pd": pd, "log": lambda *a, **k: None, "torch": torch,
          "device": torch.device("cpu"),
          "balanced_accuracy_score": balanced_accuracy_score,
          "confusion_matrix": confusion_matrix}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(SCRIPT), "exec"), ns)
    return ns


def probs_and_labels(seed=0, n=400):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(CLASSES), n)
    probs = rng.dirichlet(np.ones(len(CLASSES)), n)
    probs[np.arange(n), labels] += 1.0
    return probs / probs.sum(axis=1, keepdims=True), labels


def test_calibrate_threshold_matches_the_package():
    probs, labels = probs_and_labels()
    script = script_functions()["calibrate_threshold"]
    for target, floor in [(0.85, 0.85), (0.75, 0.70), (0.99, 0.999), (1.0, 1.0)]:
        args = (probs, labels, 0, "MEL", target, floor)
        assert script(*args) == calibration.calibrate_threshold(*args)


def test_apply_clinical_thresholds_matches_the_package():
    probs, labels = probs_and_labels(1)
    args = (probs, labels, {"MEL": 0.1, "AKIEC": 0.1}, CLASSES, ["MEL", "AKIEC"])
    preds, bacc = script_functions()["apply_clinical_thresholds"](*args)
    expected_preds, expected_bacc = calibration.apply_clinical_thresholds(*args)
    assert np.array_equal(preds, expected_preds)
    assert bacc == expected_bacc


def test_per_class_metrics_match_the_package_when_a_class_is_absent():
    preds = labels = np.array([0, 1, 1, 2])
    table = script_functions()["compute_per_class_metrics"](preds, labels, CLASSES)
    expected = metrics.compute_per_class_metrics(preds, labels, CLASSES)
    assert list(table["Clase"]) == CLASSES
    assert np.array_equal(table[["TP", "FP", "FN", "TN"]].to_numpy(),
                          expected[["TP", "FP", "FN", "TN"]].to_numpy())


def test_evaluate_confusion_matrix_keeps_absent_classes():
    n_classes = len(CLASSES)
    model = torch.nn.Linear(n_classes, n_classes, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(n_classes))
    loader = [(torch.eye(n_classes)[:3], torch.arange(3))]
    cm = script_functions()["evaluate"](model, loader, torch.nn.CrossEntropyLoss(), CLASSES)[3]
    assert cm.shape == (n_classes, n_classes)


def test_recalibration_mode_evaluates_the_best_model():
    """Runs the block of main() that evaluates the best model in LOAD_TTA_FROM_DIR mode."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    blocks = [n for n in ast.walk(tree) if isinstance(n, ast.Try)
              and ast.unparse(n.body[0]).startswith("_bm_eval =")]
    assert len(blocks) == 1
    n_classes = len(CLASSES)
    model = torch.nn.Linear(n_classes, n_classes, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(n_classes))
    other = torch.nn.Linear(n_classes, n_classes, bias=False)
    torch.nn.init.zeros_(other.weight)  # predicts class 0 for every image
    # Images of classes 0, 1 and 2, predicted as classes 0, 1 and 3
    images, labels = torch.eye(n_classes)[[0, 1, 3]], torch.tensor([0, 1, 2])
    messages = []
    ns = script_functions()
    ns.update({
        "nn": torch.nn, "log": messages.append, "classes_used": CLASSES,
        "DataLoader": lambda *a, **k: [(images, labels)], "NUM_WORKERS": 0,
        "BATCH_SIZE": {"resnet50": 3}, "_best_model_l": "resnet50",
        "_trained_models_l": {"densenet121": other, "resnet50": model}, "_test_dataset_l": None,
    })
    exec(compile(ast.Module(body=blocks, type_ignores=[]), str(SCRIPT), "exec"), ns)
    assert "_metrics_df_l" in ns, messages
    cm = ns["_final_cm_l"]
    assert cm.shape == (n_classes, n_classes)
    assert cm[0, 0] == cm[1, 1] == cm[2, 3] == 1 and cm.sum() == 3
    table = ns["_metrics_df_l"].set_index("Clase")
    assert table.loc["BCC", "FN"] == 1 and table.loc["AKIEC", "FP"] == 1
