from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.image as ji
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxls
import numpy as np
from tqdm import tqdm

from .residuals import (
    slope_consistency_residuals_horizontal_batched,
    slope_consistency_residuals_vertical_batched,
    ternary_mde_residuals_batched,
    unary_sensor_residuals_batched,
)
from .utils import (
    BiasVar,
    DepthVar,
    SlopeVar,
    compute_s_b_sampled,
    flatten_ordered_patches,
    huberize,
    precompute_mde_slopes,
    weighted,
)

if TYPE_CHECKING:
    from depth_anything_3.api import DepthAnything3


@dataclass(frozen=True)
class AnchorDDiagnostics:
    depth: jax.Array
    patch_scales: jax.Array
    patch_biases: jax.Array


@dataclass(kw_only=True)
class AnchorD:
    height: int
    width: int
    patch_size: int = 2**6
    sensor_cost_weight: float = 0.5
    mde_cost_weight: float = 2.5
    slope_cost_weight: float = 1.0
    huber_delta_unary: float = 0.002
    huber_delta_slope: float = 0.01
    patch_slope_multiplier: float = 1.0
    mde_cost: bool = field(init=False, default=True)
    slope_cost: bool = field(init=False, default=True)
    sensor_cost: bool = field(init=False, default=True)
    gaussian_sigma: float | None = 64.0
    mde_device: str = "cuda"
    _mde_model: "DepthAnything3 | None" = field(
        default=None, init=False, repr=False, compare=False
    )
    rng: jax.Array = field(default_factory=lambda: jax.random.PRNGKey(1337))
    D: DepthVar = field(init=False)  # Shape (height*width,)
    s: SlopeVar = field(init=False)  # Shape ()
    b: BiasVar = field(init=False)  # Shape ()
    slope_id_offset: int = field(init=False)
    bias_id_offset: int = field(init=False)
    height_proc: int = field(init=False)
    width_proc: int = field(init=False)
    num_patches_height: int = field(init=False)
    num_patches_width: int = field(init=False)
    num_patches: int = field(init=False)
    pixel_to_patch: jnp.ndarray = field(init=False)  # Shape (height_proc*width_proc,)
    analyzed_problem: jaxls.AnalyzedLeastSquaresProblem = field(init=False)

    def __post_init__(self) -> None:
        for name in ("height", "width", "patch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.patch_size > min(self.height, self.width):
            raise ValueError("patch_size must not exceed height or width.")
        for name in (
            "sensor_cost_weight",
            "mde_cost_weight",
            "slope_cost_weight",
            "patch_slope_multiplier",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name in ("huber_delta_unary", "huber_delta_slope"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.gaussian_sigma is not None:
            if not np.isfinite(self.gaussian_sigma) or self.gaussian_sigma <= 0:
                raise ValueError("gaussian_sigma must be finite and positive or None.")
            min_sigma = self.patch_size / 8
            if self.gaussian_sigma < min_sigma:
                raise ValueError(
                    f"gaussian_sigma must be at least {min_sigma:g} for patch_size={self.patch_size}."
                )

        # Patch related attributes
        self.num_patches_width = self.width // self.patch_size
        self.num_patches_height = self.height // self.patch_size
        self.num_patches = self.num_patches_height * self.num_patches_width
        self.height_proc = self.num_patches_height * self.patch_size
        self.width_proc = self.num_patches_width * self.patch_size

        xs = jnp.arange(self.width_proc)[None, :].repeat(self.height_proc, axis=0)
        ys = jnp.arange(self.height_proc)[:, None].repeat(self.width_proc, axis=1)
        patch_id = (ys // self.patch_size) * (self.width_proc // self.patch_size) + (
            xs // self.patch_size
        )
        self.pixel_to_patch = patch_id.ravel()

        # Prepare framework and analyze
        self.D = self._generate_D_optim(self.height_proc, self.width_proc)
        self.s, self.b = self._generate_s_b_optim(
            id_offset=self.height_proc * self.width_proc
        )
        self.analyzed_problem = self._initialize_ls_problem()

    def _generate_D_optim(
        self, height: int, width: int, id_offset: int = 0
    ) -> DepthVar:
        """
        Generate the 2D grid depth variables for the factor graph depth map.

        Args:
            height (int): Height of the depth map.
            width (int): Width of the depth map.
            id_offset (int): Offset to be added to the variable IDs. Default is `0` (no offset).

        Returns:
            _ (DepthVar): The depth optimization variables of shape `(H*W,)`.
        """
        D = DepthVar(jnp.arange(id_offset, id_offset + height * width))
        return D

    def _generate_s_b_optim(self, id_offset: int = 0) -> tuple[SlopeVar, BiasVar]:
        """
        Generate per-patch affine scale and bias optimization variables.

        Args:
            id_offset (int): Offset to be added to the variable IDs. Default is `0` (no offset).

        Returns:
            _ (tuple[SlopeVar, BiasVar]): Scale and bias variables, each with shape `(num_patches,)`.
        """
        self.slope_id_offset = id_offset
        self.bias_id_offset = id_offset + self.num_patches

        # IDs: id_offset ... id_offset + num_patches - 1
        s = SlopeVar(
            jnp.arange(self.slope_id_offset, self.slope_id_offset + self.num_patches)
        )

        # IDs: id_offset + num_patches ... id_offset + 2*num_patches - 1
        b = BiasVar(
            jnp.arange(self.bias_id_offset, self.bias_id_offset + self.num_patches)
        )

        return s, b

    def _cost_generator(self) -> Iterator[jaxls.Cost]:
        """
        Initializes the costs for the factor graph. This includes the unary sensor cost, ternary MDE cost, and slope consistency cost.

        Yields:
            _ (jaxls.Cost): Batched sensor, MDE, or slope-consistency cost.
        """
        unary_huber = huberize(delta=self.huber_delta_unary, eps=1e-12)
        slope_huber = huberize(delta=self.huber_delta_slope, eps=1e-12)

        weighted_sensor = weighted(self.sensor_cost_weight)
        weighted_mde = weighted(self.mde_cost_weight)
        weighted_slope = weighted(self.slope_cost_weight)

        unary_sensor_costs_batched = jaxls.Cost.factory(
            weighted_sensor(unary_huber(unary_sensor_residuals_batched))
        )

        ternary_mde_costs_batched = jaxls.Cost.factory(
            weighted_mde(unary_huber(ternary_mde_residuals_batched))
        )

        slope_consistency_costs_horizontal_batched = jaxls.Cost.factory(
            weighted_slope(slope_huber(slope_consistency_residuals_horizontal_batched))
        )
        slope_consistency_costs_vertical_batched = jaxls.Cost.factory(
            weighted_slope(slope_huber(slope_consistency_residuals_vertical_batched))
        )

        if self.sensor_cost:
            yield unary_sensor_costs_batched(
                self.D, jnp.ones((self.height_proc * self.width_proc,))
            )

        if self.mde_cost:
            for x_patch in range(self.num_patches_width):
                for y_patch in range(self.num_patches_height):
                    patch_idx = y_patch * self.num_patches_width + x_patch
                    s_patch, b_patch = self.s[patch_idx], self.b[patch_idx]
                    D_patch = self.D[self.pixel_to_patch == patch_idx]  # type: ignore
                    yield ternary_mde_costs_batched(
                        D_patch,
                        s_patch,
                        b_patch,
                        # Placeholder MDE values; overwritten with the input prior before solving.
                        jnp.ones((self.patch_size**2,)) * patch_idx,
                    )

        if self.slope_cost:
            # NOTE: We calculate horizontal costs between columns, i.e. (:, x+1) - (:, x)
            # Therefore iterating over columns at position x, we connect to column x + 1
            # to get the horizontal slope for every element in column x
            for x in tqdm(
                range(self.width_proc - 1),
                desc="Adding horizontal slope consistency costs",
            ):
                depth_vars_src = self.D[x :: self.width_proc]
                depth_vars_dst = self.D[x + 1 :: self.width_proc]
                is_patch_border = ((x + 1) % self.patch_size) == 0
                yield slope_consistency_costs_horizontal_batched(
                    depth_vars_src,
                    depth_vars_dst,
                    # Placeholder log slopes; overwritten with the input prior before solving.
                    jnp.ones((self.height_proc,)),
                    jnp.full(
                        (self.height_proc,),
                        self.patch_slope_multiplier if is_patch_border else 1.0,
                    ),
                )

            # NOTE: We calculate vertical costs between rows, i.e. (y+1, :) - (y, :)
            # Therefore iterating over rows at position y, we connect to row y + 1
            # to get the vertical slope for every element in row y
            for y in tqdm(
                range(self.height_proc - 1),
                desc="Adding vertical slope consistency costs",
            ):
                upper_start = y * self.width_proc
                lower_start = (y + 1) * self.width_proc
                depth_vars_src = self.D[upper_start : upper_start + self.width_proc]
                depth_vars_dst = self.D[lower_start : lower_start + self.width_proc]
                is_patch_border = ((y + 1) % self.patch_size) == 0
                yield slope_consistency_costs_vertical_batched(
                    depth_vars_src,
                    depth_vars_dst,
                    # Placeholder log slopes; overwritten with the input prior before solving.
                    jnp.ones((self.width_proc,)),
                    jnp.full(
                        (self.width_proc,),
                        self.patch_slope_multiplier if is_patch_border else 1.0,
                    ),
                )

    def _initialize_ls_problem(self) -> jaxls.AnalyzedLeastSquaresProblem:
        """
        Defines and analyzes the least squares problem given by the costs and variables.

        Returns:
            _ (jaxls.AnalyzedLeastSquaresProblem): The analyzed least squares problem.
        """
        cost_gen = self._cost_generator()
        problem = jaxls.LeastSquaresProblem(cost_gen, [self.D, self.s, self.b])
        analyzed_problem = problem.analyze()
        return analyzed_problem

    def _create_initial_guess(
        self, depth_sensor: jax.Array, depth_mde: jax.Array
    ) -> jaxls.VarValues:
        """
        Creates the initial VarValues using a globally affine-scaled MDE prediction.

        Args:
            depth_sensor (jax.Array): The sensor depth map of shape `(H, W)`.
            depth_mde (jax.Array): The MDE predicted depth map of shape `(H, W)`.

        Returns:
            _ (jaxls.VarValues): The initial VarValues for the optimization problem.
        """
        self.rng, subkey = jax.random.split(self.rng)
        s, b = compute_s_b_sampled(depth_sensor, depth_mde, 64, subkey)
        D_init_val = depth_mde * s + b
        s_init_val = jnp.full((self.num_patches,), s)
        b_init_val = jnp.full((self.num_patches,), b)

        if jnp.any(jnp.isnan(D_init_val)):
            raise ValueError("Initial depth contains NaNs after initialization.")

        # VarValues expects one trailing value dimension for each scalar variable.
        D_vv = self.D.with_value(D_init_val.reshape(-1, 1))
        s_vv = self.s.with_value(s_init_val.reshape(-1, 1))
        b_vv = self.b.with_value(b_init_val.reshape(-1, 1))
        vv = jaxls.VarValues.make([D_vv, s_vv, b_vv])

        return vv

    def _change_sensor_mde_data(
        self, depth_sensor: jax.Array, depth_mde: jax.Array
    ) -> jaxls.AnalyzedLeastSquaresProblem:
        """
        Change the sensor and MDE data in the costs of the factor graph problem.
        This is convenient to avoid reinitializing the entire problem when only the data changes.

        Args:
            depth_sensor (jax.Array): The sensor depth map of shape `(H, W)`.
            depth_mde (jax.Array): The MDE predicted depth map of shape `(H, W)`.

        Returns:
            _ (jaxls.AnalyzedLeastSquaresProblem): The updated analyzed least squares problem with the new data.
        """
        # (x, y): slope from (x, y) to (x+1, y)
        mde_slope_horizontal = precompute_mde_slopes(
            depth_mde, direction="horizontal", log=True
        )
        # (x, y): slope from (x, y) to (x, y+1)
        mde_slope_vertical = precompute_mde_slopes(
            depth_mde, direction="vertical", log=True
        )

        with jdc.copy_and_mutate(self.analyzed_problem) as m:
            new_costs = []
            for c in m._stacked_costs:
                if c.name == "unary_sensor_residuals_batched":
                    pos_args, kw_args = c.args
                    D_var, _ = pos_args
                    pos_args = (D_var, depth_sensor.flatten())
                    c.args = (pos_args, kw_args)
                    new_costs.append(c)
                elif c.name == "ternary_mde_residuals_batched":
                    pos_args, kw_args = c.args
                    D_var, s_var, b_var, _ = pos_args

                    # JaxLS may stack patch variables in a different order from the natural image grid.
                    # Reorder the MDE patches to match the stacked variable order.
                    patch_order = self.pixel_to_patch[D_var.id[:: self.patch_size**2]]
                    depth_mde_ordered = flatten_ordered_patches(
                        depth_mde, ordering=patch_order, patch_size=self.patch_size
                    )
                    pos_args = (D_var, s_var, b_var, depth_mde_ordered)
                    c.args = (pos_args, kw_args)
                    new_costs.append(c)
                elif c.name == "slope_consistency_residuals_horizontal_batched":
                    pos_args, kw_args = c.args
                    depth_vars_src, depth_vars_dst, _, slope_weights = pos_args
                    ys, xs = jnp.divmod(depth_vars_src.id, self.width_proc)
                    mde_slope = mde_slope_horizontal[ys, xs]
                    pos_args = (
                        depth_vars_src,
                        depth_vars_dst,
                        mde_slope,
                        slope_weights,
                    )
                    c.args = (pos_args, kw_args)
                    new_costs.append(c)
                elif c.name == "slope_consistency_residuals_vertical_batched":
                    pos_args, kw_args = c.args
                    depth_vars_src, depth_vars_dst, _, slope_weights = pos_args
                    ys, xs = jnp.divmod(depth_vars_src.id, self.width_proc)
                    mde_slope = mde_slope_vertical[ys, xs]
                    pos_args = (
                        depth_vars_src,
                        depth_vars_dst,
                        mde_slope,
                        slope_weights,
                    )
                    c.args = (pos_args, kw_args)
                    new_costs.append(c)
            m._stacked_costs = tuple(new_costs)
        return m

    @staticmethod
    def _as_depth(depth: np.ndarray | jax.Array, name: str) -> jax.Array:
        if not isinstance(depth, (np.ndarray, jax.Array)):
            raise TypeError(f"{name} must be a NumPy or JAX array.")
        if not np.issubdtype(depth.dtype, np.floating):
            raise ValueError(f"{name} must contain floating depth values in meters.")

        if not jax.config.jax_enable_x64:
            raise RuntimeError("AnchorD requires JAX_ENABLE_X64=true")

        return jnp.asarray(depth, dtype=jnp.float64)

    def solve(
        self,
        *,
        sensor_depth: np.ndarray | jax.Array,
        monocular_depth: np.ndarray | jax.Array,
    ) -> AnchorDDiagnostics:
        """
        Predict the depth map using the already analyzed problem by overwriting the sensor and MDE data.
        This avoids re-initializing the entire problem when only the data changes.

        Args:
            sensor_depth: Raw sensor depth map in meters.
            monocular_depth: Monocular depth prior aligned to the sensor image.

        Returns:
            The predicted depth and AnchorD-specific patch parameters.
        """
        if monocular_depth is None:
            raise ValueError("AnchorD requires monocular depth.")
        depth_sensor = self._as_depth(sensor_depth, "depth_sensor")
        depth_mde = self._as_depth(monocular_depth, "depth_mde")
        if depth_sensor.shape != (self.height, self.width):
            raise ValueError(
                f"depth_sensor has invalid shape {depth_sensor.shape}, expected ({self.height}, {self.width})"
            )
        if depth_mde.shape != (self.height, self.width):
            raise ValueError(
                f"depth_mde has invalid shape {depth_mde.shape}, expected ({self.height}, {self.width})"
            )

        # We need the input be be a multiple of the patch size
        depth_sensor_resized = ji.resize(
            depth_sensor, (self.height_proc, self.width_proc), method="nearest"
        )

        depth_mde_resized = ji.resize(
            depth_mde, (self.height_proc, self.width_proc), method="nearest"
        )

        problem_instance = self._change_sensor_mde_data(
            depth_sensor_resized, depth_mde_resized
        )
        init = self._create_initial_guess(depth_sensor_resized, depth_mde_resized)
        res = problem_instance.solve(init, verbose=False)

        D_np = res[self.D].reshape((self.height_proc, self.width_proc))
        s_np = res[self.s].reshape((self.num_patches_height, self.num_patches_width))
        b_np = res[self.b].reshape((self.num_patches_height, self.num_patches_width))

        if self.gaussian_sigma is not None:
            from .smoothing import generate_s_b_maps_conv

            s_gauss, b_gauss = generate_s_b_maps_conv(
                s_np, b_np, self.patch_size, self.gaussian_sigma
            )
            D_np = depth_mde_resized * s_gauss + b_gauss

        D_np = ji.resize(D_np, (self.height, self.width), method="nearest")

        return AnchorDDiagnostics(depth=D_np, patch_scales=s_np, patch_biases=b_np)

    def predict(
        self, *, sensor_depth: np.ndarray | jax.Array, mde_depth: np.ndarray | jax.Array
    ) -> jax.Array:
        """Predict depth from sensor measurements and a monocular prior."""
        return self.solve(sensor_depth=sensor_depth, monocular_depth=mde_depth).depth

    def predict_from_rgb(
        self, *, rgb: np.ndarray, sensor_depth: np.ndarray | jax.Array
    ) -> jax.Array:
        """Predict depth from RGB and aligned sensor measurements without intrinsics.

        RGB must be a uint8 array of shape (height, width, 3), and sensor depth
        must have shape (height, width) with values in meters. DA3 mono is
        loaded on the first call using mde_device and reused on subsequent calls.
        """
        sensor_depth = self._as_depth(sensor_depth, "sensor_depth")
        if rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"rgb has invalid shape {rgb.shape}, expected ({self.height}, {self.width}, 3)"
            )
        if rgb.dtype != np.uint8:
            raise ValueError("rgb must contain uint8 RGB values.")
        if sensor_depth.shape != (self.height, self.width):
            raise ValueError(
                f"sensor_depth has invalid shape {sensor_depth.shape}, expected ({self.height}, {self.width})"
            )

        if self._mde_model is None:
            from .models import get_da3

            self._mde_model = get_da3(model="mono", device=self.mde_device)

        prior = self._mde_model.inference([rgb], process_res=self.width).depth[0]
        import cv2

        prior = cv2.resize(
            prior, (self.width, self.height), interpolation=cv2.INTER_NEAREST
        )
        prior = prior.astype(sensor_depth.dtype, copy=False)
        monocular_depth = jax.device_put(prior, sensor_depth.device)
        return self.predict(sensor_depth=sensor_depth, mde_depth=monocular_depth)
