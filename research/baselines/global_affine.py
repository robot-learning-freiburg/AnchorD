from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Optional

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxls

from configs.config import GlobalAffineConfig
from anchord.residuals import linear_predictor_residuals_batched
from anchord.utils import BiasVar, SlopeVar


@dataclass
class LinearPredictor:
    height: int
    width: int
    num_samples: Optional[int] = 64
    rng: jax.Array = field(default_factory=lambda: jax.random.PRNGKey(1337))
    s: SlopeVar = field(init=False)  # Shape ()
    b: BiasVar = field(init=False)  # Shape ()
    analyzed_problem: jaxls.AnalyzedLeastSquaresProblem = field(init=False)

    def __post_init__(self) -> None:
        self.s, self.b = self._generate_s_b_optim()
        self.analyzed_problem = self._initialize_ls_problem()

    def _generate_s_b_optim(self, id_offset: int = 0) -> tuple[SlopeVar, BiasVar]:
        """
        Generate the affine scale and bias variables for mapping MDE predictions to metric depth.

        Args:
            id_offset (int): Offset to be added to the variable IDs. Default is `0` (no offset).

        Returns:
            _ (tuple[SlopeVar, BiasVar]): The slope and bias optimization variable.
        """
        s = SlopeVar(id_offset)
        b = BiasVar(id_offset + 1)
        return s, b

    def _cost_generator(self) -> Iterator[jaxls.Cost]:
        """
        Generate the batched cost for global affine alignment of monocular and sensor depth.

        Yields:
            _ (jaxls.Cost): The affine-alignment cost.
        """
        linear_predictor_costs_batched = jaxls.Cost.create_factory(
            linear_predictor_residuals_batched
        )

        if self.num_samples is not None:
            depth_mde = jnp.ones((self.num_samples,))
            depth_sensor = jnp.ones((self.num_samples,))
        else:
            depth_mde = jnp.ones((self.height * self.width,))
            depth_sensor = jnp.ones((self.height * self.width,))

        depth_sensor = depth_sensor.flatten()
        depth_mde = depth_mde.flatten()

        yield linear_predictor_costs_batched(self.s, self.b, depth_sensor, depth_mde)

    def _initialize_ls_problem(self) -> jaxls.AnalyzedLeastSquaresProblem:
        """
        Defines and analyzes the least squares problem given by the costs and variables.

        Returns:
            _ (jaxls.AnalyzedLeastSquaresProblem): The analyzed least squares problem.
        """
        cost_gen = self._cost_generator()
        problem = jaxls.LeastSquaresProblem(cost_gen, [self.s, self.b])
        analyzed_problem = problem.analyze()
        return analyzed_problem

    def _create_initial_guess(self) -> jaxls.VarValues:
        """
        Initialize the affine scale to `1` and bias to `0`.

        Returns:
            _ (jaxls.VarValues): The initial VarValues for the optimization problem.
        """
        s_init_val = jnp.array([1.0])
        b_init_val = jnp.array([0.0])
        s_vv = self.s.with_value(s_init_val.reshape(-1))  # s is ()
        b_vv = self.b.with_value(b_init_val.reshape(-1))  # b is ()
        vv = jaxls.VarValues.make([s_vv, b_vv])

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
        with jdc.copy_and_mutate(self.analyzed_problem) as m:
            new_costs = []
            for c in m._stacked_costs:
                if c.name == "linear_predictor_residuals_batched":
                    pos_args, _ = c.args  # Positional and keyword arguments
                    s_var, b_var, _, _ = pos_args

                    self.rng, subkey = jax.random.split(self.rng)
                    valid_mask = jnp.isfinite(depth_sensor) & jnp.isfinite(depth_mde)
                    depth_sensor_valid = depth_sensor[valid_mask]
                    depth_mde_valid = depth_mde[valid_mask]

                    if (
                        self.num_samples is not None
                    ):  # Sample only a subset of num_samples pixels
                        idx = jax.random.choice(
                            subkey,
                            depth_sensor_valid.shape[0],
                            (self.num_samples,),
                            replace=False,
                        )
                        depth_sensor_valid = depth_sensor_valid[idx]
                        depth_mde_valid = depth_mde_valid[idx]

                    depth_sensor_valid = depth_sensor_valid.reshape(1, -1)
                    depth_mde_valid = depth_mde_valid.reshape(1, -1)

                    pos_args = (s_var, b_var, depth_sensor_valid, depth_mde_valid)
                    c.args = (pos_args, {})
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
            The globally affine-aligned depth map.
        """
        depth_sensor = sensor_depth
        depth_mde = mde_depth
        if depth_mde is None:
            raise ValueError("Global affine alignment requires monocular depth.")
        problem_instance = self._change_sensor_mde_data(depth_sensor, depth_mde)
        init = self._create_initial_guess()
        res = problem_instance.solve(init, verbose=False)
        s_np = float(res[self.s][0])
        b_np = float(res[self.b][0])
        D_np = (s_np * depth_mde + b_np).astype(
            jnp.float_
        )  # Recompute depth map from s and b
        return D_np


def create_linear_predictor(cfg: GlobalAffineConfig) -> LinearPredictor:
    """
    Factory function to create a LinearPredictor instance from a configuration.

    Args:
        cfg (GlobalAffineConfig): Configuration for the global affine baseline.

    Returns:
        _ (LinearPredictor): The created LinearPredictor instance.
    """
    return LinearPredictor(
        height=cfg.height, width=cfg.width, num_samples=cfg.num_samples
    )
