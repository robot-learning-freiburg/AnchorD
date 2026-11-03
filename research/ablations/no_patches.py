from collections.abc import Iterator
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxls
from tqdm import tqdm

from anchord.residuals import (
    slope_consistency_residuals_horizontal_batched,
    slope_consistency_residuals_vertical_batched,
    ternary_mde_residuals_batched,
    unary_sensor_residuals_batched,
)
from anchord.utils import (
    BiasVar,
    DepthVar,
    SlopeVar,
    compute_s_b_sampled,
    huberize,
    precompute_mde_slopes,
    weighted,
)
from configs.config import AnchorDNoPatchesConfig


@dataclass
class AnchorDNoPatch:
    height: int
    width: int
    huber_delta_slope: float = 0.012080351671253766
    huber_delta_unary: float = 0.010257919265202834
    mde_cost_weight: float = 0.5473015374808159
    sensor_cost_weight: float = 1.7309678417512746
    slope_cost_weight: float = 8.23961314396474
    mde_cost: bool = field(init=False, default=True)
    slope_cost: bool = field(init=False, default=True)
    sensor_cost: bool = field(init=False, default=True)
    rng: jax.Array = field(default_factory=lambda: jax.random.PRNGKey(1337))
    D: DepthVar = field(init=False)  # Shape (height*width,)
    s: SlopeVar = field(init=False)  # Shape ()
    b: BiasVar = field(init=False)  # Shape ()
    analyzed_problem: jaxls.AnalyzedLeastSquaresProblem = field(init=False)

    def __post_init__(self) -> None:
        self.D = self._generate_D_optim(self.height, self.width)
        self.s, self.b = self._generate_s_b_optim(id_offset=self.height * self.width)
        self.analyzed_problem = self._initialize_ls_problem()

    def _generate_D_optim(
        self, height: int, width: int, id_offset: int = 0
    ) -> DepthVar:
        """
        Generate the 2D grid of pixel optimization variables for the Factor Graph depth map.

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
        Generate the global affine scale and bias optimization variables.

        Args:
            id_offset (int): Offset to be added to the variable IDs. Default is `0` (no offset).

        Returns:
            _ (tuple[SlopeVar, BiasVar]): The global scale and bias variables.
        """
        s = SlopeVar(id_offset)
        b = BiasVar(id_offset + 1)
        return s, b

    def _cost_generator(self) -> Iterator[jaxls.Cost]:
        """
        Initializes the costs for the factor graph. This includes the unary sensor cost, ternary MDE cost, and slope consistency cost.

        Yields:
            _ (jaxls.Cost): Batched sensor, MDE, or slope-consistency cost.
        """
        # Create costs factories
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
                self.D, jnp.ones((self.height * self.width,))
            )

        if self.mde_cost:
            yield ternary_mde_costs_batched(
                self.D,
                self.s,
                self.b,
                # Placeholder MDE values; overwritten with the input prior before solving.
                jnp.ones((self.height * self.width,)),
            )

        if self.slope_cost:
            # NOTE: We calculate horizontal costs between columns, i.e. (:, x+1) - (:, x)
            # Therefore iterating over columns at position x, we connect to column x + 1
            # to get the horizontal slope for every element in column x
            for x in tqdm(
                range(self.width - 1), desc="Adding horizontal slope consistency costs"
            ):
                depth_vars_src = self.D[x :: self.width]
                depth_vars_dst = self.D[x + 1 :: self.width]
                yield slope_consistency_costs_horizontal_batched(
                    depth_vars_src,
                    depth_vars_dst,
                    # Placeholder log slopes; overwritten with the input prior before solving.
                    jnp.ones((self.height,)),
                    jnp.ones((self.height,)),
                )

        if self.slope_cost:
            # NOTE: We calculate vertical costs between rows, i.e. (y+1, :) - (y, :)
            # Therefore iterating over rows at position y, we connect to row y + 1
            # to get the vertical slope for every element in row y
            for y in tqdm(
                range(self.height - 1), desc="Adding vertical slope consistency costs"
            ):
                upper_start = y * self.width
                lower_start = (y + 1) * self.width
                depth_vars_src = self.D[upper_start : upper_start + self.width]
                depth_vars_dst = self.D[lower_start : lower_start + self.width]
                yield slope_consistency_costs_vertical_batched(
                    depth_vars_src,
                    depth_vars_dst,
                    # Placeholder log slopes; overwritten with the input prior before solving.
                    jnp.ones((self.width,)),
                    jnp.ones((self.width,)),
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
        s_init_val = jnp.array([s])
        b_init_val = jnp.array([b])

        if jnp.any(jnp.isnan(D_init_val)):
            raise ValueError("Initial depth contains NaNs after initialization.")

        # VarValues expects one trailing value dimension for each scalar variable.
        D_vv = self.D.with_value(D_init_val.reshape(-1, 1))  # D is (H*W,)
        s_vv = self.s.with_value(s_init_val.reshape(-1))  # s is ()
        b_vv = self.b.with_value(b_init_val.reshape(-1))  # b is ()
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
                    pos_args = (D_var, s_var, b_var, depth_mde.flatten())
                    c.args = (pos_args, kw_args)
                    new_costs.append(c)
                elif c.name == "slope_consistency_residuals_horizontal_batched":
                    pos_args, kw_args = c.args
                    depth_vars_src, depth_vars_dst, _, slope_multipliers = pos_args
                    ys, xs = jnp.divmod(depth_vars_src.id, self.width)
                    mde_slope = mde_slope_horizontal[ys, xs]
                    pos_args = (
                        depth_vars_src,
                        depth_vars_dst,
                        mde_slope,
                        slope_multipliers,
                    )
                    c.args = (pos_args, kw_args)
                    new_costs.append(c)
                elif c.name == "slope_consistency_residuals_vertical_batched":
                    pos_args, kw_args = c.args
                    depth_vars_src, depth_vars_dst, _, slope_multipliers = pos_args
                    ys, xs = jnp.divmod(depth_vars_src.id, self.width)
                    mde_slope = mde_slope_vertical[ys, xs]
                    pos_args = (
                        depth_vars_src,
                        depth_vars_dst,
                        mde_slope,
                        slope_multipliers,
                    )
                    c.args = (pos_args, kw_args)
                    new_costs.append(c)
            m._stacked_costs = tuple(new_costs)
        return m

    def predict(self, *, sensor_depth: jax.Array, mde_depth: jax.Array) -> jax.Array:
        """
        Predict the depth map using the already analyzed problem by overwriting the sensor and MDE data.
        This avoids re-initializing the entire problem when only the data changes.

        Args:
            sensor_depth: Raw sensor depth map in meters.
            mde_depth: Monocular depth prior aligned to the sensor image.

        Returns:
            The predicted depth map of shape `(H, W)`.
        """
        depth_sensor = sensor_depth
        depth_mde = mde_depth
        if depth_mde is None:
            raise ValueError("AnchorD without patches requires monocular depth.")
        problem_instance = self._change_sensor_mde_data(depth_sensor, depth_mde)
        init = self._create_initial_guess(depth_sensor, depth_mde)
        res = problem_instance.solve(init)
        D_np = res[self.D].reshape((self.height, self.width))
        return D_np


def create_depth_predictor_fg(cfg: AnchorDNoPatchesConfig) -> AnchorDNoPatch:
    return AnchorDNoPatch(
        height=cfg.height,
        width=cfg.width,
        sensor_cost_weight=cfg.sensor_cost_weight,
        mde_cost_weight=cfg.mde_cost_weight,
        slope_cost_weight=cfg.slope_cost_weight,
        huber_delta_unary=cfg.huber_delta_unary,
        huber_delta_slope=cfg.huber_delta_slope,
    )
