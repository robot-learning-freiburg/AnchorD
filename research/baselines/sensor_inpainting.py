from dataclasses import dataclass

import cv2
import jax
import jax.numpy as jnp
import numpy as np

from configs.config import SensorInpaintingConfig


def inpaint_depth(depth_sensor: np.ndarray, inpaint_radius: int = 3) -> np.ndarray:
    """
    Inpaints missing depth sensor measurements using OpenCV's Navier–Stokes method.

    Args:
        depth_sensor (np.ndarray): The raw depth sensor measurements of shape `(H, W)`.
        inpaint_radius (int): The radius of the circular neighborhood of each point inpainted that is considered by the algorithm.

    Returns:
        _ (np.ndarray): The inpainted depth sensor measurements of shape `(H, W)`.
    """

    depth_pred = np.array(depth_sensor, dtype=np.float32)
    depth_pred[~np.isfinite(depth_pred)] = 0.0

    mask = (depth_pred == 0.0).astype(np.uint8) * 255
    depth_pred = cv2.inpaint(depth_pred, mask, inpaint_radius, cv2.INPAINT_NS)

    failed = (depth_pred == 0.0).sum()
    if failed > 0:
        raise ValueError(
            f"Inpainting failed to fill all pixels. {failed} pixels remain unfilled."
        )

    return depth_pred


@dataclass
class SensorInpainting:
    height: int
    width: int
    inpaint_radius: int = 3

    def predict(self, *, sensor_depth: jax.Array) -> jax.Array:
        """Fill missing sensor depth using Navier-Stokes inpainting."""
        depth_inpainted = inpaint_depth(
            np.array(sensor_depth), inpaint_radius=self.inpaint_radius
        )
        return jnp.array(depth_inpainted)


def create_inpaint_predictor(cfg: SensorInpaintingConfig) -> SensorInpainting:
    """
    Create the Navier-Stokes sensor-inpainting baseline from its configuration.

    Args:
        cfg: Hydra configuration for sensor inpainting.

    Returns:
        The configured sensor-inpainting method.
    """
    return SensorInpainting(
        height=cfg.height,
        width=cfg.width,
        inpaint_radius=cfg.inpaint_radius,
    )
