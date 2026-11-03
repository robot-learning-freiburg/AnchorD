import cv2
import numpy as np


def to_impulse_img(patch_center_vals_2D: np.ndarray, patch_size: int) -> np.ndarray:
    patch_center_vals_2D = patch_center_vals_2D.astype(np.float32)
    ph, pw = patch_center_vals_2D.shape
    height, width = ph * patch_size, pw * patch_size

    ys = np.arange(ph) * patch_size + patch_size // 2
    xs = np.arange(pw) * patch_size + patch_size // 2
    Y, X = np.meshgrid(ys, xs, indexing="ij")

    field = np.zeros((height, width), dtype=np.float32)
    valid = (Y >= 0) & (Y < height) & (X >= 0) & (X < width)
    field[Y[valid], X[valid]] = patch_center_vals_2D[valid]
    return field


def generate_s_b_maps_conv(
    s_2D: np.ndarray, b_2D: np.ndarray, patch_size: int, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate the slope and bias maps by applying Gaussian smoothing using convolution.

    Args:
        s_2D (np.ndarray): The 2D array of slopes.
        b_2D (np.ndarray): The 2D array of biases.
        patch_size (int): The size of each patch.
        sigma (float): The standard deviation for the Gaussian weight.

    Returns:
        _ (tuple[np.ndarray, np.ndarray]): The slope and bias maps after applying Gaussian smoothing.
    """
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive.")
    min_sigma = patch_size / 8
    if sigma < min_sigma:
        raise ValueError(
            f"sigma must be at least {min_sigma:g} for patch_size={patch_size}."
        )

    s_impulse_img = to_impulse_img(s_2D, patch_size)
    b_impulse_img = to_impulse_img(b_2D, patch_size)
    denom_impulse_img = to_impulse_img(np.ones_like(s_2D), patch_size)

    s_blur = cv2.GaussianBlur(
        s_impulse_img,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_CONSTANT,
    )
    b_blur = cv2.GaussianBlur(
        b_impulse_img,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_CONSTANT,
    )
    d_blur = cv2.GaussianBlur(
        denom_impulse_img,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_CONSTANT,
    )

    if np.any(d_blur <= 0):
        raise ValueError(
            "Gaussian smoothing left pixels without patch support; increase sigma."
        )

    s_map = s_blur / d_blur
    b_map = b_blur / d_blur
    return s_map, b_map
