import os.path as osp
from dataclasses import dataclass
from math import isfinite
from typing import cast

import jax

from research.datasets.clearpose_util import CPSplit


@dataclass
class SprayDConfig:
    data_root: str

    def __post_init__(self) -> None:
        if not osp.isdir(self.data_root):
            raise ValueError(
                f"SprayD root directory '{self.data_root}' does not exist or is not a directory."
            )
        self.data_root = self.data_root.rstrip("/")


@dataclass
class ClearposeConfig:
    data_root: str
    test_type: str
    sampled: bool

    def __post_init__(self) -> None:
        if not osp.isdir(self.data_root):
            raise ValueError(
                f"ClearPose root directory '{self.data_root}' does not exist or is not a directory."
            )
        self.data_root = self.data_root.rstrip("/")
        valid = CPSplit.__value__.__args__
        if self.test_type not in valid:
            raise ValueError(
                f"Test type must be one of {', '.join(valid)}. Got {self.test_type}."
            )

    @property
    def split(self) -> CPSplit:
        return cast(CPSplit, self.test_type)


@dataclass
class DatasetConfig:
    sprayd: SprayDConfig | None
    clearpose: ClearposeConfig | None

    def __post_init__(self) -> None:
        num_datasets = sum(
            dataset is not None for dataset in (self.sprayd, self.clearpose)
        )
        if num_datasets != 1:
            raise ValueError(
                f"Exactly one dataset configuration must be provided. Got {num_datasets}."
            )


@dataclass
class AnchorDConfig:
    height: int
    width: int
    patch_size: int
    sensor_cost_weight: float
    mde_cost_weight: float
    slope_cost_weight: float
    huber_delta_unary: float
    huber_delta_slope: float
    gaussian_sigma: float | None

    def __post_init__(self) -> None:
        _validate_solver_parameters(
            self.height,
            self.width,
            self.sensor_cost_weight,
            self.mde_cost_weight,
            self.slope_cost_weight,
            self.huber_delta_unary,
            self.huber_delta_slope,
        )
        if self.patch_size <= 0:
            raise ValueError("Patch size must be a positive integer.")
        if self.gaussian_sigma is not None:
            if not isfinite(self.gaussian_sigma) or self.gaussian_sigma <= 0:
                raise ValueError("Gaussian sigma must be finite and positive or None.")
            min_sigma = self.patch_size / 8
            if self.gaussian_sigma < min_sigma:
                raise ValueError(
                    f"Gaussian sigma must be at least {min_sigma:g} for patch_size={self.patch_size}."
                )


@dataclass
class AnchorDNoPatchesConfig:
    height: int
    width: int
    sensor_cost_weight: float
    mde_cost_weight: float
    slope_cost_weight: float
    huber_delta_unary: float
    huber_delta_slope: float

    def __post_init__(self) -> None:
        _validate_solver_parameters(
            self.height,
            self.width,
            self.sensor_cost_weight,
            self.mde_cost_weight,
            self.slope_cost_weight,
            self.huber_delta_unary,
            self.huber_delta_slope,
        )


def _validate_solver_parameters(
    height: int,
    width: int,
    sensor_cost_weight: float,
    mde_cost_weight: float,
    slope_cost_weight: float,
    huber_delta_unary: float,
    huber_delta_slope: float,
) -> None:
    if height <= 0 or width <= 0:
        raise ValueError("Height and width must be positive integers.")
    if sensor_cost_weight < 0 or mde_cost_weight < 0 or slope_cost_weight < 0:
        raise ValueError("Cost weights must be non-negative.")
    if huber_delta_unary <= 0 or huber_delta_slope <= 0:
        raise ValueError("Huber deltas must be positive.")


@dataclass
class GlobalAffineConfig:
    height: int
    width: int
    num_samples: int | None


@dataclass
class DepthAnythingV3MetricConfig:
    height: int
    width: int


@dataclass
class SensorInpaintingConfig:
    height: int
    width: int
    inpaint_radius: int


@dataclass
class DepthMethodConfig:
    name: str
    tags: list[str]
    anchord: AnchorDConfig | None
    anchord_no_patches: AnchorDNoPatchesConfig | None
    global_affine: GlobalAffineConfig | None
    sensor_inpainting: SensorInpaintingConfig | None
    depth_anything_v3_metric: DepthAnythingV3MetricConfig | None

    def __post_init__(self) -> None:
        methods = (
            self.anchord,
            self.anchord_no_patches,
            self.global_affine,
            self.sensor_inpainting,
            self.depth_anything_v3_metric,
        )
        num_methods = sum(method is not None for method in methods)
        if num_methods != 1:
            raise ValueError(
                f"Exactly one method configuration must be provided. Got {num_methods}."
            )


@dataclass
class RunConfig:
    @property
    def device(self) -> jax.Device:  # type: ignore
        devices = jax.devices("gpu")
        if not devices:
            raise ValueError(
                "No JAX GPU is available. Select the GPU with CUDA_VISIBLE_DEVICES."
            )
        return devices[0]


@dataclass
class Config:
    dataset: DatasetConfig
    method: DepthMethodConfig
    run: RunConfig
