"""Method registry for CPU-constrained paper experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from doppelgen.generators import (
    BayesianNetworkGenerator,
    CTGANGenerator,
    GCGenerator,
    IPFGenerator,
    TransformerGenerator,
    VineGenerator,
)


@dataclass(frozen=True)
class MethodSpec:
    name: str
    cls: Callable[..., Any]
    params: dict[str, Any] = field(default_factory=dict)
    fit_params: dict[str, Any] = field(default_factory=dict)
    modern: bool = False
    serial_only: bool = False
    max_rows: int | None = None

    def build(
        self,
        target_data: pd.DataFrame,
        data_type_info: dict,
        *,
        random_state: int | None,
    ) -> Any:
        return self.cls(
            target_data,
            data_type_info,
            random_state=random_state,
            **self.params,
        )


def method_specs(
    *,
    profile: str = "smoke",
    ipf_bins: int | None = None,
    include_ctgan: bool = True,
    include_transformer: bool = True,
    method_config: dict[str, Any] | None = None,
) -> list[MethodSpec]:
    """Return the methods enabled for a run profile."""
    if ipf_bins is None:
        ipf_bins = 5
    specs = [
        MethodSpec("IPF", IPFGenerator, fit_params={"max_bins": ipf_bins}),
        MethodSpec("GCopula", GCGenerator),
        MethodSpec("Vine", VineGenerator, max_rows=5000),
        MethodSpec("BayesianNet", BayesianNetworkGenerator, max_rows=5000),
    ]

    from .config import load_method_config

    profile = str(profile).lower()
    method_config = method_config or load_method_config(profile)
    ctgan_epochs = 1 if profile == "smoke" else 100
    transformer_epochs = 1 if profile == "smoke" else 100

    def configured_params(method: str, defaults: dict[str, Any]) -> dict[str, Any]:
        params = dict(defaults)
        method_block = (method_config or {}).get("methods", {}).get(method, {})
        overrides = (
            method_block.get("params", {}) if isinstance(method_block, dict) else {}
        )
        for key, value in overrides.items():
            if key not in params:
                continue
            if key in {"generator_dim", "discriminator_dim"} and isinstance(
                value, list
            ):
                params[key] = tuple(value)
            else:
                params[key] = value
        return params

    if include_ctgan:
        params = configured_params(
            "CTGAN",
            {
                "epochs": ctgan_epochs,
                "batch_size": 50,
                "pac": 1,
                "embedding_dim": 32,
                "generator_dim": (64, 64),
                "discriminator_dim": (64, 64),
                "verbose": False,
                "cuda": False,
            },
        )
        params["cuda"] = False
        params["verbose"] = False
        specs.append(
            MethodSpec(
                "CTGAN",
                CTGANGenerator,
                params=params,
                modern=True,
                serial_only=True,
            )
        )

    if include_transformer:
        params = configured_params(
            "Transformer",
            {
                "min_bins": 2,
                "max_bins": 25,
                "d_model": 32,
                "nhead": 2,
                "num_layers": 2,
                "batch_size": 64,
                "epochs": transformer_epochs,
                "mask_prob": 0.15,
                "lr": 1e-3,
                "dropout": 0.1,
                "verbose": False,
            },
        )
        params["verbose"] = False
        specs.append(
            MethodSpec(
                "Transformer",
                TransformerGenerator,
                params=params,
                modern=True,
                serial_only=True,
            )
        )

    return specs


def method_names(**kwargs: Any) -> list[str]:
    return [spec.name for spec in method_specs(**kwargs)]
