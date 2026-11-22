"""T1 smoke tests: interpreter version, required packages, data files present."""
import importlib
import json
import sys

import pytest

import stride

REQUIRED = ["pandas", "numpy", "sklearn", "torch", "interpret", "catboost", "sksurv",
            "fairlearn", "shap", "dice_ml", "optuna", "mlflow", "streamlit", "yaml"]
REAL_LAYER_FILES = ["students.csv", "enrolments.csv", "terms.csv", "outcomes.csv",
                    "audit_attributes.csv", "verification.json"]


def test_python_version():
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize("module", REQUIRED)
def test_required_package_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("name", REAL_LAYER_FILES)
def test_real_layer_file_present(name):
    assert (stride.REAL_LAYER_DIR / name).is_file()


def test_verification_json_readable():
    v = json.loads((stride.REAL_LAYER_DIR / "verification.json").read_text())
    assert v["students"] == 4424
