from dataclasses import dataclass, field

import cv2
import jax
import jax.numpy as jnp
import numpy as np
from depth_anything_3.api import DepthAnything3

from configs.config import DepthAnythingV3MetricConfig
from anchord.models import get_da3


@dataclass
class DAV3Metric:
    height: int
    width: int
    model: DepthAnything3 = field(init=False)

    def __post_init__(self) -> None:
        self.model = get_da3(model="metric", device="cuda")

    def predict(self, *, rgb: np.ndarray, intrinsics: np.ndarray) -> jax.Array:
        """Predict metric depth from RGB and intrinsics at the configured `(height, width)` resolution."""
        orig_h, orig_w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bgr_resized = cv2.resize(bgr, (self.width, self.height))
        pred = self.model.inference([bgr_resized], process_res=self.width).depth[0]
        fx = intrinsics[0, 0] * self.width / orig_w
        fy = intrinsics[1, 1] * self.height / orig_h
        pred_metric = pred * ((fx + fy) / 2) / 300
        pred_metric_resized = cv2.resize(pred_metric, (self.width, self.height))
        return jnp.array(pred_metric_resized)


def get_dav3_metric_predictor(cfg: DepthAnythingV3MetricConfig) -> DAV3Metric:
    return DAV3Metric(height=cfg.height, width=cfg.width)
