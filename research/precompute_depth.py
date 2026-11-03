import logging
import os
import os.path as osp
from typing import Literal

import cv2
import numpy as np
from tqdm import tqdm

from anchord.datasets.sprayd import SprayD
from anchord.models import get_da3
from research.datasets.clearpose import ClearPose
from research.datasets.clearpose_util import CPTestset
from research.datasets.scannetpp import ScanNetPPScene

logger = logging.getLogger(__name__)


def precompute_da3_sprayd(
    sprayd_root: str, device: str = "cuda", metric: bool = False
) -> None:
    """
    Precompute Depth Anything 3 depth maps for the SprayD dataset.

    Args:
        sprayd_root (str): Root directory of the SprayD dataset.
        device (str): Device to run the model on. Defaults to "cuda".
        metric (bool): Precompute metric predictions instead of mono predictions. Defaults to False.

    Returns:
        None
    """
    sprayd = SprayD(sprayd_root)
    model_name: Literal["mono", "metric"] = "metric" if metric else "mono"
    model = get_da3(model=model_name, device=device)
    output_name = f"dav3_{model_name}"
    output_dir = osp.join(sprayd_root, output_name)
    os.makedirs(output_dir, exist_ok=True)

    for idx in tqdm(
        range(len(sprayd)), desc=f"Precomputing DA3 {model_name} for SprayD"
    ):
        scene, pose, cam = sprayd.idx_to_scenePoseCam[idx]
        save_path = osp.join(
            output_dir, f"scene{scene:02d}_pose{pose:02d}_{cam}_{output_name}.npy"
        )
        if osp.isfile(save_path):
            continue

        rgb = sprayd.load_rgb_by_idx(idx)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        prediction: np.ndarray = model.inference([bgr], process_res=rgb.shape[1]).depth[
            0
        ]
        prediction = cv2.resize(
            prediction, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        np.save(save_path, prediction)


def precompute_da3_clearpose(clearpose_root: str, device: str = "cuda") -> None:
    """
    Precompute Depth Anything 3 mono depth maps for sampled ClearPose test splits.

    Args:
        clearpose_root (str): Root directory of the ClearPose dataset.
        device (str): Device to run the model on. Defaults to "cuda".

    Returns:
        None
    """
    da3_mono = get_da3(model="mono", device=device)

    os.makedirs(osp.join(clearpose_root, "dav3_mono"), exist_ok=True)

    for test_set in CPTestset.__value__.__args__:
        print("processing test set:", test_set)
        clearpose = ClearPose(clearpose_root, _split=test_set)
        for idx in tqdm(
            range(len(clearpose)), desc=f"Precomputing DA3 for ClearPose - {test_set}"
        ):
            set_, scene, frame = clearpose.idx_to_frame[idx]
            save_path_mono = osp.join(
                clearpose_root,
                "dav3_mono",
                f"set{set_:02d}_scene{scene:02d}_frame{frame:06d}_dav3_mono.npy",
            )

            if osp.isfile(save_path_mono):
                continue

            rgb = clearpose.load_rgb(idx)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            pred_mono: np.ndarray = da3_mono.inference(
                [bgr], process_res=rgb.shape[1]
            ).depth[0]

            pred_mono = cv2.resize(
                pred_mono, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST
            )

            np.save(save_path_mono, pred_mono)


def precompute_da3_scannetpp(
    scannet_root: str,
    height: int = 720,
    device: str = "cuda",
) -> None:
    """
    Precompute Depth Anything 3 depth maps for the ScanNet++ dataset.

    Args:
        scannet_root: Directory containing the ScanNet++ scene folders.
        height (int): Height to resize the input images to before feeding into the model. The width will be scaled accordingly. Defaults to 720.
        device: Device used for Depth Anything 3 inference.

    Returns:
        None
    """
    da3_mono = get_da3(model="mono", device=device)

    scenes = sorted(
        scene
        for scene in os.listdir(scannet_root)
        if osp.isdir(osp.join(scannet_root, scene, "iphone"))
    )
    dataset_root = osp.dirname(osp.normpath(scannet_root))
    for i, scene in enumerate(scenes):
        scene_root = osp.join(scannet_root, scene)
        scannet_scene = ScanNetPPScene(scene=scene, root_dir=dataset_root)
        sample = scannet_scene.load_rgb(0)
        h, w = sample.shape[:2]
        aspect_ratio = w / h
        width = int(height * aspect_ratio)

        print(
            f"Processing ScanNet++ scene {scene} with resized dimensions: {height}x{width}"
        )
        save_dir = osp.join(scene_root, "dav3_mono", f"{height}x{width}")
        os.makedirs(save_dir, exist_ok=True)
        for idx in tqdm(
            range(len(scannet_scene)), desc=f"ScanNet++ ({scene}) {i + 1}/{len(scenes)}"
        ):
            rgb = scannet_scene.load_rgb(idx)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            pred_mono: np.ndarray = da3_mono.inference(
                [bgr], process_res=bgr.shape[1]
            ).depth[0]
            pred_mono = cv2.resize(
                pred_mono, (width, height), interpolation=cv2.INTER_NEAREST
            )
            save_path = osp.join(save_dir, f"frame{idx:06d}_dav3_mono.npy")
            np.save(save_path, pred_mono)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "--sprayd", action="store_true", help="Precompute for SprayD dataset"
    )
    parser.add_argument(
        "--clearpose", action="store_true", help="Precompute for ClearPose dataset"
    )
    parser.add_argument(
        "--scannetpp", action="store_true", help="Precompute for ScanNet++ dataset"
    )

    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to run the model on"
    )
    parser.add_argument(
        "--metric",
        action="store_true",
        help="Precompute DA3 metric predictions for SprayD; the default is DA3 mono",
    )

    parser.add_argument("--sprayd_root", type=str, default="./sprayd")
    parser.add_argument("--cp_root", type=str, default="./clearpose")
    parser.add_argument("--scannetpp_root", type=str, default="./scannetpp/data")

    args = parser.parse_args()
    if not any([args.sprayd, args.clearpose, args.scannetpp]):
        parser.error(
            "At least one of --sprayd, --clearpose, or --scannetpp must be specified."
        )

    if args.sprayd:
        precompute_da3_sprayd(args.sprayd_root, device=args.device, metric=args.metric)

    if args.clearpose:
        precompute_da3_clearpose(args.cp_root, device=args.device)

    if args.scannetpp:
        precompute_da3_scannetpp(args.scannetpp_root, device=args.device)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
