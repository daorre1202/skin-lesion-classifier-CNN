"""
Tests for the training entry point scripts/train.py.

Verifies:
- The script imports, so every name it uses exists in the module it is imported from
"""

import importlib.util
from pathlib import Path

TRAIN_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "train.py"


def load_train_script():
    """Import scripts/train.py as a module without running main()."""
    spec   = importlib.util.spec_from_file_location("train_script", TRAIN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTrainScript:

    def test_imports(self):
        """The script imports and exposes its entry point."""
        module = load_train_script()
        assert callable(module.main)
