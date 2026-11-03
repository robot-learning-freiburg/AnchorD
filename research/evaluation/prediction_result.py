import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """
    Represents the result of a single depth prediction, including error metrics.
    """

    rgb: np.ndarray
    depth_source: np.ndarray
    depth_mde: np.ndarray | None
    depth_pred: np.ndarray
    depth_gt: np.ndarray
    object_mask: np.ndarray

    def __post_init__(self) -> None:
        if not np.all(np.isfinite(self.depth_pred)):
            logger.warning("Predicted depth map contains non-finite values!")

    # ### Masks ###
    @property
    def mask_valid(self) -> np.ndarray:
        return np.isfinite(self.depth_gt) & np.isfinite(self.depth_pred)

    @property
    def mask_object_valid(self) -> np.ndarray:
        return self.mask_valid & self.object_mask.astype(bool)

    @property
    def mask_background_valid(self) -> np.ndarray:
        return self.mask_valid & (~self.object_mask.astype(bool))

    # ### Number of pixels ###
    @property
    def num_px(self) -> int:
        return int(np.sum(self.mask_valid))

    @property
    def num_px_objects(self) -> int:
        return int(np.sum(self.mask_object_valid))

    @property
    def num_px_background(self) -> int:
        return int(np.sum(self.mask_background_valid))

    # ### Predicted Depth Maps ###
    @property
    def depth_pred_objects(self) -> np.ndarray:
        return np.where(self.mask_object_valid, self.depth_pred, np.nan)

    @property
    def depth_pred_background(self) -> np.ndarray:
        return np.where(self.mask_background_valid, self.depth_pred, np.nan)

    @property
    def depth_gt_objects(self) -> np.ndarray:
        return np.where(self.mask_object_valid, self.depth_gt, np.nan)

    @property
    def depth_gt_background(self) -> np.ndarray:
        return np.where(self.mask_background_valid, self.depth_gt, np.nan)

    # ### Difference Maps ###
    @property
    def diff_map(self) -> np.ndarray:
        return self.depth_pred - self.depth_gt

    @property
    def diff_map_objects(self) -> np.ndarray:
        return np.where(self.mask_object_valid, self.diff_map, np.nan)

    @property
    def diff_map_background(self) -> np.ndarray:
        return np.where(self.mask_background_valid, self.diff_map, np.nan)

    # ### Error Maps ###

    @property
    def error_map(self) -> np.ndarray:
        return np.abs(self.diff_map)

    @property
    def error_map_objects(self) -> np.ndarray:
        return np.where(self.mask_object_valid, self.error_map, np.nan)

    @property
    def error_map_background(self) -> np.ndarray:
        return np.where(self.mask_background_valid, self.error_map, np.nan)

    # ### MAE ###
    @property
    def mae(self) -> float:
        return float(np.nanmean(self.error_map))

    @property
    def mae_std(self) -> float:
        return float(np.nanstd(self.error_map))

    @property
    def mae_objects(self) -> float:
        return float(np.nanmean(self.error_map_objects))

    @property
    def mae_std_objects(self) -> float:
        return float(np.nanstd(self.error_map_objects))

    @property
    def mae_background(self) -> float:
        return float(np.nanmean(self.error_map_background))

    @property
    def mae_std_background(self) -> float:
        return float(np.nanstd(self.error_map_background))

    # ### MAE Rel ###
    @property
    def rel(self) -> float:
        return float(np.nanmean(self.error_map / self.depth_gt))

    @property
    def rel_std(self) -> float:
        return float(np.nanstd(self.error_map / self.depth_gt))

    @property
    def rel_objects(self) -> float:
        return float(np.nanmean(self.error_map_objects / self.depth_gt_objects))

    @property
    def rel_std_objects(self) -> float:
        return float(np.nanstd(self.error_map_objects / self.depth_gt_objects))

    @property
    def rel_background(self) -> float:
        return float(np.nanmean(self.error_map_background / self.depth_gt_background))

    @property
    def rel_std_background(self) -> float:
        return float(np.nanstd(self.error_map_background / self.depth_gt_background))

    # ### MSE ###

    @property
    def mse(self) -> float:
        return float(np.nanmean(self.error_map**2))

    @property
    def mse_std(self) -> float:
        return float(np.nanstd(self.error_map**2))

    @property
    def mse_objects(self) -> float:
        return float(np.nanmean(self.error_map_objects**2))

    @property
    def mse_std_objects(self) -> float:
        return float(np.nanstd(self.error_map_objects**2))

    @property
    def mse_background(self) -> float:
        return float(np.nanmean(self.error_map_background**2))

    @property
    def mse_std_background(self) -> float:
        return float(np.nanstd(self.error_map_background**2))
