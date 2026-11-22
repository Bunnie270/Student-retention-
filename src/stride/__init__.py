"""STRIDE: fairness-aware, explainable student retention DSS."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "stride_real"
REAL_LAYER_DIR = DATA_DIR / "real_layer"
SEMI_LAYER_DIR = DATA_DIR / "semi_layer"
RESULTS_DIR = ROOT / "results"
CONFIGS_DIR = ROOT / "configs"

__version__ = "0.1.0"
