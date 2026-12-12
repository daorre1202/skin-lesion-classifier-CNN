"""
Tests for the training entry point scripts/train.py.

Verifies:
- The script imports, so every name it uses exists in the module it is imported from
- The command line no longer accepts --load-tta, which never loaded saved arrays
"""

import importlib.util
import sys
from pathlib import Path

import pytest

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

    def test_load_tta_option_is_rejected(self, monkeypatch, capsys):
        """--load-tta is not a valid option; --config alone still parses."""
        module = load_train_script()

        monkeypatch.setattr(sys, 'argv', ['train.py', '--config', 'config.yaml'])
        assert module.parse_args().config == 'config.yaml'

        monkeypatch.setattr(sys, 'argv', ['train.py', '--config', 'config.yaml',
                                          '--load-tta', 'outputs/run'])
        with pytest.raises(SystemExit):
            module.parse_args()
        assert "unrecognized arguments: --load-tta" in capsys.readouterr().err
