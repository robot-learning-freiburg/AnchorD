import logging
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Literal, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from tqdm import tqdm

from research.datasets.scannetpp import (
    SCANNETPP_SCENES,
    ScanNetPPScene,
    ScanNetPPSceneId,
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCANNET_ROOT = str(PROJECT_ROOT / "scannetpp")
DEFAULT_OUTPUT_ROOT = str(PROJECT_ROOT / "data" / "scannetpp")


def precompute_anchord_prediction(
    scannet_root: str = DEFAULT_SCANNET_ROOT,
    scene_id: ScanNetPPSceneId = "88cf747085",
    size: tuple[int, int] = (720, 960),
    save_folder: str = "./data/scannetpp/depth",
) -> None:
    """
    Precomputes the depth predictions for a given ScanNet++ scene using the AnchorD (Ours) and saves them as .npy files.

    Args:
        scannet_root: Root directory of the ScanNet++ toolkit and data.
        scene_id (str): ID of the ScanNet++ scene to process. Default is "88cf747085".
        size (tuple[int, int]): Desired size (height, width) for resizing the depth maps. Default is (720, 960).
        save_folder (str): Directory where the predicted depth maps will be saved.

    Returns:
        None
    """
    import jax.numpy as jnp

    from configs.config import AnchorDConfig
    from research.factories import create_depth_predictor_fg_super

    scene = ScanNetPPScene(scene_id, scannet_root)
    h, w = size
    predictor = create_depth_predictor_fg_super(
        AnchorDConfig(
            height=h,
            width=w,
            patch_size=64,
            sensor_cost_weight=0.5,
            mde_cost_weight=2.5,
            slope_cost_weight=1.0,
            huber_delta_unary=0.002,
            huber_delta_slope=0.01,
            gaussian_sigma=64.0,
        )
    )

    os.makedirs(os.path.join(save_folder, "anchord", scene_id), exist_ok=True)
    for idx in range(len(scene)):
        depth_iphone = scene.load_depth_iphone(idx)
        depth_iphone_resized = cv2.resize(
            depth_iphone, (w, h), interpolation=cv2.INTER_LINEAR
        )
        mde = scene.load_precomputed_mde(idx)
        if depth_iphone_resized.shape != (h, w) or mde.shape != (h, w):
            raise ValueError(
                f"Expected shapes {(h, w)}, got {depth_iphone_resized.shape} and {mde.shape}"
            )

        pred_depth_np = np.asarray(
            predictor.predict(
                sensor_depth=jnp.array(depth_iphone_resized),
                mde_depth=jnp.array(mde),
            ),
            dtype=np.float32,
        )
        save_path = os.path.join(
            save_folder, "anchord", scene_id, f"frame_{idx:06d}.npy"
        )
        np.save(save_path, pred_depth_np)


def precompute_metric_dav3(
    scannet_root: str = DEFAULT_SCANNET_ROOT,
    scene_id: ScanNetPPSceneId = "88cf747085",
    size: tuple[int, int] = (720, 960),
    save_folder: str = "./data/scannetpp/depth",
) -> None:
    # Import DA3 only when this optional baseline is requested. Importing it at
    # module startup also initializes optional 3D Gaussian rendering support.
    from anchord.models import get_da3

    scene = ScanNetPPScene(scene_id, scannet_root)
    h, w = size
    dav3_metric = get_da3(model="metric", device="cuda")
    os.makedirs(os.path.join(save_folder, "dav3_metric", scene_id), exist_ok=True)

    for idx in tqdm(range(len(scene)), desc="DA3 metric on ScanNet++"):
        rgb = scene.load_rgb(idx)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bgr_resized = cv2.resize(bgr, (w, h))

        intrinsics = scene.load_intrinsics(idx)
        scale = w / rgb.shape[1]
        intrinsics_scaled = intrinsics * scale
        fx, fy = intrinsics_scaled[0, 0], intrinsics_scaled[1, 1]
        if fx != fy:
            raise ValueError(
                f"Expected fx and fy to be the same after scaling, got fx={fx} and fy={fy}"
            )

        pred = dav3_metric.inference([bgr_resized], process_res=w).depth[0]
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)

        # Rescale the DA3 metric prediction by the focal-length ratio (focal / 300).
        # See here: https://github.com/ByteDance-Seed/Depth-Anything-3/issues/19
        pred_metric = pred * fx / 300.0

        save_path = os.path.join(
            save_folder, "dav3_metric", scene_id, f"frame_{idx:06d}.npy"
        )
        np.save(save_path, pred_metric)


def scannet_precompute_pointclouds(
    scannet_root: str = DEFAULT_SCANNET_ROOT,
    depth_pred_root: str = "./data/scannetpp/depth",
    method: Literal["anchord", "dav3_metric"] = "anchord",
    scene_id: ScanNetPPSceneId = "88cf747085",
    shape: tuple[int, int] = (720, 960),
    save_folder: str = "./data/scannetpp/pointclouds",
) -> None:
    """
    Generate and save per-frame point clouds in world coordinates using Open3D.
    Project predicted depth using camera intrinsics and transform the points
    using the corresponding camera poses.

    Args:
        scannet_root: ScanNet++ root containing the `data/` directory.
        depth_pred_root: Directory where the predicted depth maps are stored.
        method: Prediction method, either `anchord` or `dav3_metric`.
        scene_id: ID of the ScanNet++ scene to process.
        shape: Required `(height, width)` of the predicted depth maps. RGB images
            are resized to this shape and camera intrinsics are scaled accordingly.
        save_folder: Output root for PLY files, organized by method and scene.

    Returns:
        None
    """
    scene = ScanNetPPScene(scene_id, scannet_root)
    height, width = shape

    s0 = scene.load_rgb(0)
    height_orig, width_orig = s0.shape[:2]

    for idx in tqdm(range(len(scene)), desc=f"{scene.name} - frame"):
        depth_pred = np.load(
            os.path.join(depth_pred_root, method, scene_id, f"frame_{idx:06d}.npy")
        )
        if depth_pred.shape != (height, width):
            raise ValueError(
                f"Expected shape {(height, width)}, got {depth_pred.shape}"
            )
        rgb = scene.load_rgb(idx)
        rgb = cv2.resize(rgb, (width, height))

        intrinsic = scene.load_intrinsics(idx)
        fx, fy, cx, cy = (
            intrinsic[0, 0],
            intrinsic[1, 1],
            intrinsic[0, 2],
            intrinsic[1, 2],
        )
        sx, sy = width / width_orig, height / height_orig
        extrinsic = scene.load_pose(idx)

        depth_o3d = o3d.geometry.Image(depth_pred.astype(np.float32))
        color_o3d = o3d.geometry.Image(rgb.astype(np.uint8))
        intrinsics_o3d = o3d.camera.PinholeCameraIntrinsic(
            width=width, height=height, fx=fx * sx, fy=fy * sy, cx=cx * sx, cy=cy * sy
        )

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d, depth_scale=1.0, convert_rgb_to_intensity=False
        )

        pc = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, intrinsics_o3d, extrinsic=np.eye(4)
        )
        pc.transform(extrinsic)

        save_path = os.path.join(save_folder, method, scene_id, f"frame_{idx:06d}.ply")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        o3d.io.write_point_cloud(save_path, pc)


def scannet_precompute_pointclouds_iphone(
    scannet_root: str = DEFAULT_SCANNET_ROOT,
    scene_id: ScanNetPPSceneId = "88cf747085",
    save_folder: str = "./data/scannetpp/pointclouds",
) -> None:
    scene = ScanNetPPScene(scene_id, scannet_root)
    for idx in tqdm(range(len(scene)), desc=f"{scene.name} - frame"):
        depth_iphone = scene.load_depth_iphone(idx)
        rgb = scene.load_rgb(idx)
        intrinsic = scene.load_intrinsics(idx).copy()
        s = (
            depth_iphone.shape[1] / rgb.shape[1]
        )  # RGB and depth aligned, but different scales
        intrinsic[:2] *= s
        fx, fy, cx, cy = (
            intrinsic[0, 0],
            intrinsic[1, 1],
            intrinsic[0, 2],
            intrinsic[1, 2],
        )
        extrinsic = scene.load_pose(idx)
        rgb_rescaled = cv2.resize(rgb, (depth_iphone.shape[1], depth_iphone.shape[0]))

        depth_o3d = o3d.geometry.Image(depth_iphone.astype(np.float32))
        color_o3d = o3d.geometry.Image(rgb_rescaled.astype(np.uint8))
        intrinsics_o3d = o3d.camera.PinholeCameraIntrinsic(
            width=rgb_rescaled.shape[1],
            height=rgb_rescaled.shape[0],
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d, depth_scale=1.0, convert_rgb_to_intensity=False
        )

        pc = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, intrinsics_o3d, extrinsic=np.eye(4)
        )
        pc.transform(extrinsic)

        save_path = os.path.join(
            save_folder, "iphone", scene_id, f"frame_{idx:06d}.ply"
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        o3d.io.write_point_cloud(save_path, pc)


def scannet_viz_3D(
    start_stop_step: tuple[int, Optional[int], int] = (0, None, 1),
    idxs: Optional[list[int]] = None,
    pointcloud_root: str = "./data/scannetpp/pointclouds",
    method: Literal["anchord", "dav3_metric", "iphone"] = "anchord",
    scene_id: ScanNetPPSceneId = "88cf747085",
    subsample_voxel_size: Optional[float] = None,
    color_gradient: bool = True,
    remove_outliers: bool = True,
    save_folder: str = "./data/scannetpp/combined",
) -> None:
    if idxs is None:
        start, stop, step = start_stop_step
        if stop is None:
            stop = len(os.listdir(os.path.join(pointcloud_root, method, scene_id)))
        idxs = list(range(start, stop, step))

    full_pc = o3d.geometry.PointCloud()

    for idx in tqdm(idxs, desc="Loading point clouds"):
        pc_path = os.path.join(
            pointcloud_root, method, scene_id, f"frame_{idx:06d}.ply"
        )
        pc = o3d.io.read_point_cloud(pc_path)
        if remove_outliers:
            pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        if subsample_voxel_size is not None:
            pc = pc.voxel_down_sample(voxel_size=subsample_voxel_size)
        full_pc += pc

    # Color gradient in z-direction
    if color_gradient:
        colors = np.asarray(full_pc.points)
        colors = (colors - colors.min(axis=0)) / (
            colors.max(axis=0) - colors.min(axis=0) + 1e-8
        )  # Normalize to [0, 1]
        colors = plt.cm.jet(colors[:, 2])[:, :3]
        full_pc.colors = o3d.utility.Vector3dVector(colors)

    # Save point cloud
    os.makedirs(save_folder, exist_ok=True)
    color_suffix = "_gradient" if color_gradient else ""
    save_path = os.path.join(
        save_folder, f"{method}_{len(idxs)}frames_{scene_id}{color_suffix}.ply"
    )
    o3d.io.write_point_cloud(save_path, full_pc)
    logger.info(f"Saved combined point cloud to {save_path}")


def main() -> None:
    parser = ArgumentParser(
        description="Patch Factor Graph Depth prediction experiment on ScanNet++"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--precompute-depth",
        action="store_true",
        help="Precompute depth predictions for the given ScanNet++ scene",
    )
    group.add_argument(
        "--precompute-point-clouds",
        action="store_true",
        help="Precompute 3D point clouds for the given ScanNet++ scene",
    )
    group.add_argument(
        "--viz3D",
        action="store_true",
        help="Merge and save 3D point clouds for the given ScanNet++ scene",
    )

    idx_group = parser.add_mutually_exclusive_group(required=False)
    idx_group.add_argument(
        "--idxs",
        nargs="+",
        type=int,
        default=None,
        help="List of frame indices to merge (only used with --viz3D). If empty, merges all frames.",
    )
    idx_group.add_argument(
        "--start-stop-step",
        type=int,
        nargs="+",
        default=(0, None, 1),  # All frames
        help="Start and end frame indices for visualization in 3D (only used with --viz3D). If not set, visualizes all frames.",
    )

    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="Voxel size for downsampling the merged point cloud (only used with --viz3D). If not set, no downsampling is applied.",
    )

    parser.add_argument(
        "--scene",
        choices=SCANNETPP_SCENES + ["*"],
        default="*",
        help="ID of the ScanNet++ scene to process (default: * => all scenes).",
    )
    parser.add_argument(
        "--model",
        choices=["anchord", "dav3_metric", "iphone"],
        default="anchord",
        help="Model to use for depth prediction (default: anchord)",
    )
    parser.add_argument(
        "--scannet-root",
        default=DEFAULT_SCANNET_ROOT,
        help="ScanNet++ toolkit root containing the data directory.",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory for predicted depths, per-frame point clouds, and combined point clouds.",
    )
    parser.add_argument(
        "--color-gradient",
        action="store_true",
        help="Apply a color gradient to the merged point cloud (only used with --viz3D).",
    )
    parser.add_argument(
        "--keep-outliers",
        action="store_false",
        dest="remove_outliers",
        help="Keep statistical outliers when combining point clouds.",
    )

    args = parser.parse_args()
    if len(args.start_stop_step) not in (2, 3):
        parser.error(
            "--start-stop-step requires exactly 2 or 3 integer arguments (start, step) or (start, stop, step)"
        )
    if len(args.start_stop_step) == 2:
        args.start_stop_step.insert(1, None)  # Go until the end

    if args.model == "iphone" and not args.precompute_point_clouds and not args.viz3D:
        parser.error(
            "--model iphone can only be used with --precompute-point-clouds or --viz3D"
        )

    scenes = SCANNETPP_SCENES if args.scene == "*" else [args.scene]
    depth_root = os.path.join(args.output_root, "depth")
    pointcloud_root = os.path.join(args.output_root, "pointclouds")
    combined_root = os.path.join(args.output_root, "combined")
    if args.precompute_depth and args.model == "anchord":
        for scene in scenes:
            precompute_anchord_prediction(
                scannet_root=args.scannet_root,
                scene_id=scene,
                save_folder=depth_root,
            )
    elif args.precompute_depth and args.model == "dav3_metric":
        for scene in scenes:
            precompute_metric_dav3(
                scannet_root=args.scannet_root,
                scene_id=scene,
                save_folder=depth_root,
            )
    elif args.precompute_point_clouds:
        for scene in scenes:
            if args.model == "iphone":
                scannet_precompute_pointclouds_iphone(
                    scannet_root=args.scannet_root,
                    scene_id=scene,
                    save_folder=pointcloud_root,
                )
            else:
                scannet_precompute_pointclouds(
                    scannet_root=args.scannet_root,
                    depth_pred_root=depth_root,
                    method=args.model,
                    scene_id=scene,
                    save_folder=pointcloud_root,
                )
    elif args.viz3D:
        for scene in scenes:
            scannet_viz_3D(
                idxs=args.idxs,
                start_stop_step=args.start_stop_step,
                method=args.model,
                scene_id=scene,
                subsample_voxel_size=args.voxel_size,
                color_gradient=args.color_gradient,
                remove_outliers=args.remove_outliers,
                pointcloud_root=pointcloud_root,
                save_folder=combined_root,
            )


if __name__ == "__main__":
    main()
