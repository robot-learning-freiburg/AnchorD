import os

os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")

from argparse import ArgumentParser
from dataclasses import dataclass

import cv2
import dotenv
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from tqdm import tqdm

from anchord import AnchorD
from configs.config import Config, DatasetConfig, DepthMethodConfig
from research.ablations.no_patches import AnchorDNoPatch, create_depth_predictor_fg
from research.baselines.depth_anything_v3_metric import (
    DAV3Metric,
    get_dav3_metric_predictor,
)
from research.baselines.global_affine import LinearPredictor, create_linear_predictor
from research.baselines.sensor_inpainting import (
    SensorInpainting,
    create_inpaint_predictor,
)
from anchord.datasets.base import BaseDataset
from research.datasets.clearpose import create_clearpose_dataset
from research.evaluation.aggregate_metrics import pooled_metric
from research.evaluation.prediction_result import PredictionResult
from research.factories import create_depth_predictor_fg_super, create_sprayd_dataset


@dataclass
class Evaluator:
    depth_predictor: (
        AnchorD | AnchorDNoPatch | LinearPredictor | SensorInpainting | DAV3Metric
    )
    dataset: BaseDataset
    device: jax.Device  # type: ignore

    def _eval_single(self, idx: int) -> PredictionResult:
        with jax.default_device(self.device):
            # ### Load data ###
            rgb, depth_sensor, depth_gt, object_mask = self.dataset[idx]
            depth_mde = None
            match self.depth_predictor:
                case AnchorD() | AnchorDNoPatch() | LinearPredictor():
                    depth_mde = self.dataset.load_precomputed_mde(idx, "dav3_mono")

            # ### Resize to predictors image size ###
            orig_h, orig_w = rgb.shape[:2]
            height, width = self.depth_predictor.height, self.depth_predictor.width
            rgb = cv2.resize(rgb, (width, height))
            depth_sensor = cv2.resize(
                depth_sensor, (width, height), interpolation=cv2.INTER_NEAREST
            )
            if depth_mde is not None:
                depth_mde = cv2.resize(
                    depth_mde, (width, height), interpolation=cv2.INTER_NEAREST
                )
            depth_gt = cv2.resize(
                depth_gt, (width, height), interpolation=cv2.INTER_NEAREST
            )
            object_mask = cv2.resize(
                object_mask.astype(np.int32),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.bool_)

            match self.depth_predictor:
                case AnchorD() | AnchorDNoPatch() | LinearPredictor() as predictor:
                    if depth_mde is None:
                        raise ValueError(
                            "The selected method requires monocular depth."
                        )
                    depth_pred_jax = predictor.predict(
                        sensor_depth=jnp.array(depth_sensor, dtype=jnp.float64),
                        mde_depth=jnp.array(depth_mde, dtype=jnp.float64),
                    )
                case SensorInpainting() as predictor:
                    depth_pred_jax = predictor.predict(
                        sensor_depth=jnp.array(depth_sensor, dtype=jnp.float64),
                    )
                case DAV3Metric() as predictor:
                    intrinsics = self.dataset.load_intrinsics(idx).copy()
                    intrinsics[0, :] *= width / orig_w
                    intrinsics[1, :] *= height / orig_h
                    depth_pred_jax = predictor.predict(rgb=rgb, intrinsics=intrinsics)
                case _:
                    raise TypeError(
                        f"Unsupported depth method: {type(self.depth_predictor).__name__}"
                    )
            depth_pred = np.array(depth_pred_jax)

            res = PredictionResult(
                rgb=rgb,
                depth_source=depth_sensor,
                depth_mde=depth_mde,
                depth_pred=depth_pred,
                depth_gt=depth_gt,
                object_mask=object_mask,
            )

        return res

    def eval_all(self) -> None:
        """
        Evaluate all samples and report pooled MAE, RMSE, and REL by region.

        Returns:
            None
        """

        data_buffer = []
        for idx in tqdm(range(len(self.dataset)), desc="Sample"):
            res = self._eval_single(idx)

            dataset_dict = {
                name: val
                for name, val in zip(
                    self.dataset.get_col_names(), self.dataset.get_col_vals(idx)
                )
            }

            result_dict = {
                # MAE
                "mae": res.mae,
                "mae_objects": res.mae_objects,
                "mae_background": res.mae_background,
                "mae_std": res.mae_std,
                "mae_std_objects": res.mae_std_objects,
                "mae_std_background": res.mae_std_background,
                # REL
                "rel": res.rel,
                "rel_objects": res.rel_objects,
                "rel_background": res.rel_background,
                "rel_std": res.rel_std,
                "rel_std_objects": res.rel_std_objects,
                "rel_std_background": res.rel_std_background,
                # MSE
                "mse": res.mse,
                "mse_objects": res.mse_objects,
                "mse_background": res.mse_background,
                "mse_std": res.mse_std,
                "mse_std_objects": res.mse_std_objects,
                "mse_std_background": res.mse_std_background,
                # Num pixels
                "num_px": res.num_px,
                "num_px_objects": res.num_px_objects,
                "num_px_background": res.num_px_background,
            }
            data_buffer.append({**dataset_dict, **result_dict})

        # Compute global Metrics
        data = pd.DataFrame(data_buffer)
        # MAE
        mae_pooled, _ = pooled_metric(
            data["mae"].to_numpy(),
            data["mae_std"].to_numpy(),
            data["num_px"].to_numpy(),
        )
        mae_objects_pooled, _ = pooled_metric(
            data["mae_objects"].to_numpy(),
            data["mae_std_objects"].to_numpy(),
            data["num_px_objects"].to_numpy(),
        )
        mae_background_pooled, _ = pooled_metric(
            data["mae_background"].to_numpy(),
            data["mae_std_background"].to_numpy(),
            data["num_px_background"].to_numpy(),
        )

        # REL
        rel_pooled, _ = pooled_metric(
            data["rel"].to_numpy(),
            data["rel_std"].to_numpy(),
            data["num_px"].to_numpy(),
        )
        rel_objects_pooled, _ = pooled_metric(
            data["rel_objects"].to_numpy(),
            data["rel_std_objects"].to_numpy(),
            data["num_px_objects"].to_numpy(),
        )
        rel_background_pooled, _ = pooled_metric(
            data["rel_background"].to_numpy(),
            data["rel_std_background"].to_numpy(),
            data["num_px_background"].to_numpy(),
        )

        # MSE
        mse_pooled, _ = pooled_metric(
            data["mse"].to_numpy(),
            data["mse_std"].to_numpy(),
            data["num_px"].to_numpy(),
        )
        mse_pooled_objects, _ = pooled_metric(
            data["mse_objects"].to_numpy(),
            data["mse_std_objects"].to_numpy(),
            data["num_px_objects"].to_numpy(),
        )
        mse_pooled_background, _ = pooled_metric(
            data["mse_background"].to_numpy(),
            data["mse_std_background"].to_numpy(),
            data["num_px_background"].to_numpy(),
        )

        print(
            "\n"
            "Region      MAE    RMSE   REL\n"
            f"Objects     {mae_objects_pooled:.3f}  {np.sqrt(mse_pooled_objects):.3f}  {rel_objects_pooled:.3f}\n"
            f"Background  {mae_background_pooled:.3f}  {np.sqrt(mse_pooled_background):.3f}  {rel_background_pooled:.3f}\n"
            f"Full        {mae_pooled:.3f}  {np.sqrt(mse_pooled):.3f}  {rel_pooled:.3f}"
        )


def create_evaluator(cfg: Config) -> Evaluator:
    dataset: BaseDataset
    if cfg.dataset.sprayd is not None:
        dataset = create_sprayd_dataset(cfg.dataset.sprayd)
    elif cfg.dataset.clearpose is not None:
        dataset = create_clearpose_dataset(cfg.dataset.clearpose)
    else:
        raise ValueError("Exactly one dataset configuration must be provided.")

    depth_predictor: (
        AnchorD | AnchorDNoPatch | LinearPredictor | SensorInpainting | DAV3Metric
    )
    if cfg.method.anchord is not None:
        depth_predictor = create_depth_predictor_fg_super(cfg.method.anchord)
    elif cfg.method.anchord_no_patches is not None:
        depth_predictor = create_depth_predictor_fg(cfg.method.anchord_no_patches)
    elif cfg.method.global_affine is not None:
        depth_predictor = create_linear_predictor(cfg.method.global_affine)
    elif cfg.method.sensor_inpainting is not None:
        depth_predictor = create_inpaint_predictor(cfg.method.sensor_inpainting)
    elif cfg.method.depth_anything_v3_metric is not None:
        depth_predictor = get_dav3_metric_predictor(cfg.method.depth_anything_v3_metric)
    else:
        raise ValueError("Exactly one method configuration must be provided.")

    return Evaluator(
        depth_predictor=depth_predictor,
        dataset=dataset,
        device=cfg.run.device,
    )


# ##### Hydra & Argparse integration #############################
def create_config(
    config_folder: str, config_name: str, hydra_args: list[str] | None = None
) -> Config:
    # Link yaml groups to dataclasses
    cs = ConfigStore.instance()
    cs.store(name="base_config", node=Config)
    cs.store(group="dataset", name="base_dataset", node=DatasetConfig)
    cs.store(group="method", name="base_method", node=DepthMethodConfig)

    # Convert DictConfig to dataclass
    with hydra.initialize(config_folder, version_base=None):
        _cfg = hydra.compose(config_name=config_name, overrides=hydra_args)
    cfg = OmegaConf.to_object(_cfg)
    assert isinstance(cfg, Config)  # Make typechecker happy :)

    return cfg


def setup_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Evaluate depth predictors on the SprayD or ClearPose dataset."
    )
    parser.add_argument(
        "--config-path",
        type=str,
        required=False,
        default="../../configs",
        help="Path to the configuration file.",
    )

    parser.add_argument(
        "--config-name",
        type=str,
        required=False,
        default="config.yaml",
        help="Name of the configuration file",
    )

    return parser


def main() -> None:
    parser = setup_parser()
    # Hydra uses "foo=bar" style args, they are ignored from argparse by parsing only known arguments!

    args, hydra_args = parser.parse_known_args()
    cfg = create_config(args.config_path, args.config_name, hydra_args)
    print(f"Evaluating method: {cfg.method.name}", flush=True)
    evaluator = create_evaluator(cfg)
    evaluator.eval_all()


if __name__ == "__main__":
    dotenv.load_dotenv()
    if os.environ.get("JAX_ENABLE_X64", "").lower() != "true":
        raise OSError(
            "JAX_ENABLE_X64 must be set to 'true' for the solver's required numerical precision."
        )
    main()
