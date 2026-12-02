"""Published settings and smaller settings for checking the workflow."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
EXPERIMENTS = (
    "real_aggregate",
    "student_t_nu_sweep",
    "student_t_n_continuation",
    "student_t_dim_continuation",
    "student_t_rho_continuation",
)
HARROW_IPF_BINS = 4
HARROW_IPF_MAX_CELLS = 2_000_000


def profile_settings(profile):
    profiles = json.loads((CONFIG / "experiments.json").read_text())
    if profile not in profiles:
        raise ValueError(f"Unknown profile: {profile}")
    return profiles[profile]


def load_method_config(profile="paper", path=None):
    config = json.loads(Path(path or CONFIG / "methods.json").read_text())
    if profile == "smoke":
        for block in config["methods"].values():
            block["params"]["epochs"] = 1
    return config


def output_directory(path):
    """Keep generated files separate from code, inputs and publication assets."""
    path = Path(path).resolve()
    if path == ROOT or not path.is_relative_to(ROOT / "outputs"):
        raise ValueError("Choose an output directory inside outputs/")
    return path
