"""
Defines the raw residual functions for jaxls factor graph costs.
"""

import jax
import jax.numpy as jnp
import jaxls

from .utils import BiasVar, DepthVar, SlopeVar


def unary_sensor_residuals_batched(
    vals: jaxls.VarValues,
    depth_vars: DepthVar,
    depth_sensor: jax.Array,
) -> jax.Array:
    """
    Compute residuals for depth sensor measurements.

    Args:
        vals (jaxls.VarValues): Current variable values. This is provided by the jaxls framework.
        depth_vars (DepthVar): jaxls symbolic variable for the flattened depth map of shape `(H*W,)`.
        depth_sensor (jax.Array): The depth sensor measurement at the corresponding pixel positions of shape `(H*W,)`.

    Returns:
        _ (jax.Array): Masked sensor residuals of shape `(H*W,)`.
    """
    depth_val = vals[depth_vars]
    mask = jnp.isfinite(depth_sensor)
    depth_sensor = jnp.nan_to_num(depth_sensor, nan=0.0)
    residuals = (depth_val - depth_sensor) * mask
    return residuals


def ternary_mde_residuals_batched(
    vals: jaxls.VarValues,
    depth_vars: DepthVar,
    s_var: SlopeVar,
    b_var: BiasVar,
    depth_mde: jax.Array,
) -> jax.Array:
    """
    Compute ternary MDE residuals coupling depth, affine scale, and bias.

    Args:
        vals (jaxls.VarValues): Current variable values. This is provided by the jaxls framework.
        depth_vars (DepthVar): Depth variables for the selected pixels, with shape `(N,)`.
        s_var (SlopeVar): The scale of the MDE -> metric transformation.
        b_var (BiasVar): The bias of the MDE -> metric transformation.
        depth_mde (jax.Array): MDE predictions at the selected pixels, with shape `(N,)`.

    Returns:
        _ (jax.Array): Masked monocular residuals of shape `(N,)`.
    """
    depth_val = vals[depth_vars]
    mask = jnp.isfinite(depth_mde)
    s_val = vals[s_var]
    b_val = vals[b_var]
    depth_mde = jnp.nan_to_num(depth_mde, nan=0.0)
    cost = (depth_val - (s_val * depth_mde + b_val)) * mask
    return cost


def slope_consistency_residuals_vertical_batched(
    vals: jaxls.VarValues,
    depth_vars_src: DepthVar,
    depth_vars_dst: DepthVar,
    mde_log_slope: jax.Array,
    slope_weights: jax.Array,
) -> jax.Array:
    """
    Return weighted differences between predicted and prior vertical log-depth slopes,
    masking non-finite prior slopes.

    This uses the same formula as `slope_consistency_residuals_horizontal_batched`.
    Separate function names distinguish horizontal and vertical costs when updating prior data.

    Args:
        vals (jaxls.VarValues): Current variable values. This is provided by the jaxls framework.
        depth_vars_src (DepthVar): jaxls symbolic variable for the starting pixels to compute the slope of shape `(n,)`.
        depth_vars_dst (DepthVar): jaxls symbolic variable for the ending pixels to compute the slope of shape `(n,)`.
        mde_log_slope (jax.Array): Precomputed log slopes from the MDE predictions of shape `(n,)`.
        slope_weights (jax.Array): Weights for each slope residual of shape `(n,)`,
            for example to increase the influence of slope consistency at patch borders.

    Returns:
        _ (jax.Array): Weighted, masked vertical log-slope residuals of shape `(n,)`.
    """
    depth_val_src = vals[depth_vars_src]
    depth_val_dst = vals[depth_vars_dst]

    mask = jnp.isfinite(mde_log_slope)
    mde_log_slope = jnp.nan_to_num(mde_log_slope, nan=0.0)
    slope_val = jnp.log(jnp.clip(depth_val_dst, min=1e-8)) - jnp.log(
        jnp.clip(depth_val_src, min=1e-8)
    )
    return (slope_val - mde_log_slope) * slope_weights * mask


def slope_consistency_residuals_horizontal_batched(
    vals: jaxls.VarValues,
    depth_vars_src: DepthVar,
    depth_vars_dst: DepthVar,
    mde_log_slope: jax.Array,
    slope_weights: jax.Array,
) -> jax.Array:
    """
    Return weighted differences between predicted and prior horizontal log-depth slopes,
    masking non-finite prior slopes.

    Args:
        vals (jaxls.VarValues): Current variable values. This is provided by the jaxls framework.
        depth_vars_src (DepthVar): jaxls symbolic variable for the starting pixels to compute the slope of shape `(n,)`.
        depth_vars_dst (DepthVar): jaxls symbolic variable for the ending pixels to compute the slope of shape `(n,)`.
        mde_log_slope (jax.Array): Precomputed log slopes from the MDE predictions of shape `(n,)`.
        slope_weights (jax.Array): Weights for each slope residual of shape `(n,)`,
            for example to increase the influence of slope consistency at patch borders.

    Returns:
        _ (jax.Array): Weighted, masked horizontal log-slope residuals of shape `(n,)`.
    """
    depth_val_src = vals[depth_vars_src]
    depth_val_dst = vals[depth_vars_dst]

    mask = jnp.isfinite(mde_log_slope)
    mde_log_slope = jnp.nan_to_num(mde_log_slope, nan=0.0)
    slope_val = jnp.log(jnp.clip(depth_val_dst, min=1e-8)) - jnp.log(
        jnp.clip(depth_val_src, min=1e-8)
    )
    return (slope_val - mde_log_slope) * slope_weights * mask


# ##### Linear Predictor residuals #####
def linear_predictor_residuals_batched(
    vals: jaxls.VarValues,
    s_var: SlopeVar,
    b_var: BiasVar,
    depth_sensor: jax.Array,
    depth_mde: jax.Array,
) -> jax.Array:
    """
    Return affine-alignment residuals `depth_sensor - (s * depth_mde + b)`,
    masking non-finite sensor measurements.

    Args:
        vals (jaxls.VarValues): Current variable values. This is provided by the jaxls framework.
        s_var (SlopeVar): The scale of the MDE -> metric transformation.
        b_var (BiasVar): The bias of the MDE -> metric transformation.
        depth_sensor (jax.Array): The depth sensor measurement at the corresponding pixel positions of shape `(N,)`.
        depth_mde (jax.Array): The MDE predicted depth at the corresponding pixel positions of shape `(N,)`.

    Returns:
        _ (jax.Array): Masked affine-alignment residuals of shape `(N,)`.
    """
    s_val = vals[s_var]
    b_val = vals[b_var]

    mask = jnp.isfinite(depth_sensor)
    depth_sensor = jnp.nan_to_num(depth_sensor, nan=0.0)
    residuals = (depth_sensor - (s_val * depth_mde + b_val)) * mask
    assert isinstance(residuals, jax.Array)  # Make typechecker happy :)
    return residuals
