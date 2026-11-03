import functools
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from jaxls import Var


class DepthVar(Var[jnp.float_], default_factory=lambda: jnp.zeros((1,))): ...


class SlopeVar(Var[jnp.float_], default_factory=lambda: jnp.ones((1,))): ...


class BiasVar(Var[jnp.float_], default_factory=lambda: jnp.zeros((1,))): ...


def huberize(
    delta: float = 1.0, eps: float = 1e-12
) -> Callable[[Callable[..., jax.Array]], Callable[..., jax.Array]]:
    """
    Creates a decorator that applies the Huber loss weighting to the residuals produced by the decorated function.

    Args:
        delta (float): The Huber threshold parameter. Residuals with absolute value less than `delta` are treated as inliers.
        eps (float): A small constant to avoid division by zero.

    Returns:
        _ (Callable[[Callable[..., jax.Array]], Callable[..., jax.Array]]): A decorator that applies Huber loss weighting.
    """

    def decorator(f: Callable[..., jax.Array]) -> Callable[..., jax.Array]:
        @functools.wraps(f)
        def wrapped(*args, **kwargs) -> jax.Array:
            r = f(*args, **kwargs)
            a = jnp.abs(r)
            a = jax.lax.stop_gradient(a)  # Huber weights are constants in IRLS!
            w = jnp.where(a <= delta, 1.0, jnp.sqrt(delta / jnp.clip(a, min=eps)))
            return w * r

        return wrapped

    return decorator


def weighted(
    weight: float,
) -> Callable[[Callable[..., jax.Array]], Callable[..., jax.Array]]:
    """
    Creates a decorator that applies a constant weight to the residuals produced by the decorated function.

    Args:
        weight (float): The constant weight to apply to the residuals.

    Returns:
        _ (Callable[[Callable[..., jax.Array]], Callable[..., jax.Array]]): A decorator that applies the constant weight.
    """

    def decorator(f: Callable[..., jax.Array]) -> Callable[..., jax.Array]:
        @functools.wraps(f)
        def wrapped(*args, **kwargs) -> jax.Array:
            r = f(*args, **kwargs)
            return weight * r

        return wrapped

    return decorator


def compute_s_b_sampled(
    depth_sensor: jnp.ndarray,
    depth_mde: jnp.ndarray,
    num_samples: int,
    subkey: jnp.ndarray,
) -> tuple[float, float]:
    """
    Computes optimal scaling `s` and bias `b` parameters to align the monocular depth estimator (MDE) predictions to the depth sensor measurements using a random subset of valid pixels.

    Args:
        depth_sensor (jnp.ndarray): The raw depth sensor measurements of shape `(H, W)`.
        depth_mde (jnp.ndarray): The monocular depth estimator (MDE) predictions of shape `(H, W)`.
        num_samples (int): The number of random valid pixels to sample for computing the scaling and bias.
        subkey (jnp.ndarray): A JAX random key for sampling.

    Returns:
        s (float): The computed scaling factor.
        b (float): The computed bias term.
    """
    mask = jnp.isfinite(depth_sensor) & jnp.isfinite(depth_mde)
    valid_depth_sensor = depth_sensor[mask]
    valid_depth_mde = depth_mde[mask]

    idx = jax.random.choice(
        subkey, valid_depth_sensor.shape[0], shape=(num_samples,), replace=False
    )
    sampled_depth_sensor = valid_depth_sensor[idx]
    sampled_depth_mde = valid_depth_mde[idx]

    A = jnp.stack([sampled_depth_mde, jnp.ones_like(sampled_depth_mde)], axis=1)
    b = sampled_depth_sensor

    x, _, _, _ = jnp.linalg.lstsq(A, b, rcond=None)
    s, b = x

    return float(s), float(b)


def precompute_mde_slopes(
    depth_mde: jax.Array,
    direction: Literal["horizontal", "vertical"],
    log: bool = True,
    eps: float = 1e-12,
) -> jax.Array:
    """
    Compute differences between neighboring pixels in depth or log depth.
    Horizontal differences are `depth[i, j+1] - depth[i, j]`; vertical differences
    are `depth[i+1, j] - depth[i, j]`. With `log=True`, clip the input to `eps`
    and apply the logarithm before computing differences.

    Args:
        depth_mde (jax.Array): The MDE predicted depth map of shape `(H, W)`.
        direction (Literal["horizontal", "vertical"]): The direction to compute the slopes. Either "horizontal" or "vertical".
        log (bool): Whether to compute the log slopes. Default is `True`.
        eps (float): Minimum depth before taking logarithms. Default is `1e-12`.

    Returns:
        _ (jax.Array): The precomputed slopes of shape `(H, W-1)` if direction is "horizontal", or `(H-1, W)` if direction is "vertical".

    """
    if log is True:
        depth_mde = jnp.clip(depth_mde, min=eps)
        depth_mde = jnp.log(depth_mde)

    match direction:
        case "horizontal":
            mde_slope = depth_mde[:, 1:] - depth_mde[:, :-1]
        case "vertical":
            mde_slope = depth_mde[1:, :] - depth_mde[:-1, :]
        case _:
            raise ValueError(
                f"Invalid mode '{direction}'. Must be either 'horizontal' or 'vertical'."
            )
    return mde_slope


def flatten_ordered_patches(
    arr: jnp.ndarray, ordering: jnp.ndarray, patch_size: int
) -> jnp.ndarray:
    """
    Flatten a 2D array into contiguous patches in the specified order.
    Each patch has shape `(patch_size, patch_size)` and is flattened in row-major order.

    Args:
        arr (jnp.ndarray): The input array of shape `(H, W)`.
        ordering (jnp.ndarray): The ordering of patches of shape `(num_patches,)`, where each element is the patch index.
        patch_size (int): The size of each patch.

    Returns:
        _ (jnp.ndarray): The flattened array of shape `(H*W,)` with pieces ordered according to the given ordering.
    """
    if arr.ndim != 2:
        raise ValueError(f"Input array must be 2D, but got {arr.ndim}D.")

    H, W = arr.shape
    if H % patch_size != 0 or W % patch_size != 0:
        raise ValueError(
            f"Input array shape ({H}, {W}) must be divisible by patch_size {patch_size}."
        )

    num_patches_height = H // patch_size
    num_patches_width = W // patch_size
    num_patches = num_patches_height * num_patches_width

    ordering = jnp.asarray(ordering)
    if ordering.shape[0] != num_patches:
        raise ValueError(
            f"Ordering length {ordering.shape[0]} does not match number of patches {num_patches}."
        )

    patches = (
        arr.reshape(
            num_patches_height, patch_size, num_patches_width, patch_size
        )  # [ph, p_size, pw, p_size]
        .transpose(0, 2, 1, 3)  # [ph, pw, p_size, p_size]
        .reshape(num_patches, patch_size * patch_size)  # [ph, pw, p_size**2]
    )

    return patches[ordering].reshape(H * W)
