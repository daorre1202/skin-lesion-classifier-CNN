from __future__ import annotations

"""
Weighted ensemble inference over multiple CNN models.

Each model's contribution is proportional to its validation BACC.
Validation BACC (not test BACC) is used for weighting to ensure the
test set remains completely unseen during all design decisions.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader


def compute_ensemble_probs(
    models:       dict,
    val_baccs:    dict,
    data_loaders: dict[str, DataLoader],
    device:       torch.device,
) -> tuple[np.ndarray, list]:
    """
    Run weighted ensemble inference over a dataset.

    Each model runs on its own DataLoader, because the models can expect
    different input sizes (300 px for EfficientNet-B3 and 224 px for the
    other two in configs/config.yaml). All loaders must yield the same
    samples in the same order (shuffle=False); the labels are checked to
    match across models.

    Args:
        models:       {model_name: nn.Module}
        val_baccs:    {model_name: float} — used to compute weights
        data_loaders: {model_name: DataLoader} (shuffle=False), one per model
        device:       target device

    Returns:
        (sum_probs, labels)
        sum_probs: (N, C) array of weighted averaged probabilities
        labels:    list of true class indices

    Raises:
        TypeError:  if data_loaders is not a dict
        ValueError: if a model has no DataLoader, or if the labels of a
                    model's DataLoader differ from those of the first model
    """
    if not isinstance(data_loaders, dict):
        raise TypeError("data_loaders must be a dict {model_name: DataLoader}")

    missing = [name for name in models if name not in data_loaders]
    if missing:
        raise ValueError(f"No DataLoader for model(s): {missing}")

    total_bacc   = sum(val_baccs.values())
    sum_probs    = None
    all_labels   = None

    for name, model in models.items():
        weight = val_baccs[name] / total_bacc
        model.eval()
        batch_probs, batch_labels = [], []

        with torch.no_grad():
            for x, y in data_loaders[name]:
                probs = torch.softmax(model(x.to(device)), dim=1)
                batch_probs.append(probs.cpu().numpy())
                batch_labels.extend(y.numpy())

        model_probs = np.vstack(batch_probs) * weight

        if sum_probs is None:
            sum_probs  = model_probs
            all_labels = batch_labels
        else:
            if not np.array_equal(batch_labels, all_labels):
                raise ValueError(
                    f"Labels from the DataLoader of '{name}' do not match "
                    f"those of the first model"
                )
            sum_probs += model_probs

    return sum_probs, all_labels


def get_ensemble_weights(val_baccs: dict) -> dict:
    """Return normalised weights proportional to validation BACC."""
    total = sum(val_baccs.values())
    return {name: bacc / total for name, bacc in val_baccs.items()}
