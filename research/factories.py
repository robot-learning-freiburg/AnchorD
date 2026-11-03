"""Construct library objects from paper experiment configurations."""

from anchord import AnchorD
from anchord.datasets import SprayD
from configs.config import AnchorDConfig, SprayDConfig


def create_depth_predictor_fg_super(cfg: AnchorDConfig) -> AnchorD:
    return AnchorD(
        height=cfg.height,
        width=cfg.width,
        sensor_cost_weight=cfg.sensor_cost_weight,
        mde_cost_weight=cfg.mde_cost_weight,
        slope_cost_weight=cfg.slope_cost_weight,
        huber_delta_unary=cfg.huber_delta_unary,
        huber_delta_slope=cfg.huber_delta_slope,
        patch_size=cfg.patch_size,
        gaussian_sigma=cfg.gaussian_sigma,
    )


def create_sprayd_dataset(cfg: SprayDConfig) -> SprayD:
    return SprayD(
        data_root=cfg.data_root,
    )
