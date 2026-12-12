"""
Tests for weighted ensemble inference.

Verifies:
- Each model runs on its own DataLoader, at its own input size
- The output is the validation-BACC-weighted average of the model probabilities
- Mismatched labels between DataLoaders raise an error
- A model without a DataLoader raises an error
- A single DataLoader instead of one per model is rejected before loading any sample
"""

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from skin_classifier.models.ensemble import compute_ensemble_probs

N_CLASSES = 7
DEVICE    = torch.device("cpu")


class SizeCheckModel(nn.Module):
    """Returns fixed logits and records the spatial size of every input batch."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float)
        self.sizes  = set()

    def forward(self, x):
        self.sizes.add(tuple(x.shape[-2:]))
        return self.logits.expand(x.shape[0], -1)


class CountingDataset(Dataset):
    """Counts how many samples are loaded."""

    def __init__(self, n):
        self.n      = n
        self.loaded = 0

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        self.loaded += 1
        return torch.zeros(3, 8, 8), 0


def make_loader(img_size, labels):
    images = torch.zeros(len(labels), 3, img_size, img_size)
    return DataLoader(TensorDataset(images, torch.tensor(labels)),
                      batch_size=2, shuffle=False)


def random_logits(seed):
    return np.random.default_rng(seed).normal(size=N_CLASSES).tolist()


class TestComputeEnsembleProbs:

    def test_each_model_uses_its_own_input_size(self):
        """Every model receives the images of its own DataLoader."""
        sizes  = {'resnet50': 8, 'densenet121': 8, 'efficientnet_b3': 12}
        labels = [0, 1, 2, 3, 4]
        models = {name: SizeCheckModel(random_logits(i))
                  for i, name in enumerate(sizes)}
        loaders = {name: make_loader(size, labels) for name, size in sizes.items()}

        compute_ensemble_probs(models, {name: 0.8 for name in sizes}, loaders, DEVICE)

        for name, size in sizes.items():
            assert models[name].sizes == {(size, size)}

    def test_weighted_average(self):
        """Output is the validation-BACC-weighted average of the softmax outputs."""
        labels    = [0, 1, 2, 3]
        val_baccs = {'a': 0.6, 'b': 0.9}
        logits    = {'a': random_logits(0), 'b': random_logits(1)}
        models    = {name: SizeCheckModel(logits[name]) for name in logits}
        loaders   = {'a': make_loader(8, labels), 'b': make_loader(12, labels)}

        probs, out_labels = compute_ensemble_probs(models, val_baccs, loaders, DEVICE)

        expected = sum(
            val_baccs[name] / 1.5 * torch.softmax(torch.tensor(logits[name]), dim=0).numpy()
            for name in logits
        )
        assert probs.shape == (len(labels), N_CLASSES)
        np.testing.assert_allclose(probs, np.tile(expected, (len(labels), 1)), rtol=1e-6)
        assert list(out_labels) == labels

    def test_mismatched_labels_raise(self):
        """DataLoaders that yield different labels are rejected."""
        models  = {'a': SizeCheckModel(random_logits(0)),
                   'b': SizeCheckModel(random_logits(1))}
        loaders = {'a': make_loader(8, [0, 1, 2]), 'b': make_loader(12, [0, 2, 1])}

        with pytest.raises(ValueError, match="do not match"):
            compute_ensemble_probs(models, {'a': 0.8, 'b': 0.8}, loaders, DEVICE)

    def test_missing_loader_raises(self):
        """Every model needs a DataLoader."""
        models  = {'a': SizeCheckModel(random_logits(0)),
                   'b': SizeCheckModel(random_logits(1))}
        loaders = {'a': make_loader(8, [0, 1])}

        with pytest.raises(ValueError, match="No DataLoader"):
            compute_ensemble_probs(models, {'a': 0.8, 'b': 0.8}, loaders, DEVICE)

    def test_single_loader_raises_type_error(self):
        """Passing one DataLoader instead of a dict fails before loading any sample."""
        models  = {'a': SizeCheckModel(random_logits(0)),
                   'b': SizeCheckModel(random_logits(1))}
        dataset = CountingDataset(4)

        with pytest.raises(TypeError, match="must be a dict"):
            compute_ensemble_probs(models, {'a': 0.8, 'b': 0.8},
                                   DataLoader(dataset, batch_size=2), DEVICE)
        assert dataset.loaded == 0
