import json
import logging
import os
import os.path as osp
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

type ScanNetPPSceneId = Literal["5371eff4f9", "88cf747085", "f3685d06a9"]
SCANNETPP_SCENES: list[ScanNetPPSceneId] = ["5371eff4f9", "88cf747085", "f3685d06a9"]
DEFAULT_SCANNETPP_ROOT = str(Path(__file__).resolve().parents[2] / "scannetpp")


logger = logging.getLogger(__name__)


@dataclass
class ScanNetPPScene:
    scene: str = field(default=SCANNETPP_SCENES[0])
    root_dir: str = field(default=DEFAULT_SCANNETPP_ROOT)
    scene_dir: str = field(init=False)
    rgb_paths: list[str] = field(default_factory=list, init=False)
    depth_iphone_paths: list[str] = field(default_factory=list, init=False)
    frame_to_idx: dict[int, int] = field(default_factory=dict, init=False)
    idx_to_frame: dict[int, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.scene_dir = osp.join(self.root_dir, "data", self.scene)
        self.parse_folder_scene()

    @property
    def name(self) -> str:
        return f"ScanNet++ ({self.scene})"

    def parse_folder_scene(self) -> None:
        # RGB images
        rgb_path_regex = osp.join(
            self.scene_dir, "iphone", "rgb", "frame_" + 6 * "[0-9]" + ".jpg"
        )
        rgb_paths = sorted(glob(rgb_path_regex))
        rgb_frames = {
            int(osp.basename(path).split("_")[1].split(".")[0]) for path in rgb_paths
        }

        # iPhone depth images
        depth_iphone_path_regex = osp.join(
            self.scene_dir, "iphone", "depth", "frame_" + 6 * "[0-9]" + ".png"
        )
        depth_iphone_paths = sorted(glob(depth_iphone_path_regex))
        depth_iphone_frames = {
            int(osp.basename(path).split("_")[1].split(".")[0])
            for path in depth_iphone_paths
        }

        frames = sorted(rgb_frames & depth_iphone_frames)
        if len(frames) == 0:
            raise ValueError(
                f"No synchronized frames found in scene {self.scene} at {self.root_dir}"
            )
        for idx, frame in enumerate(frames):
            self.frame_to_idx[frame] = idx
            self.idx_to_frame[idx] = frame
            rgb_path = osp.join(
                self.scene_dir, "iphone", "rgb", f"frame_{frame:06d}.jpg"
            )
            depth_iphone_path = osp.join(
                self.scene_dir, "iphone", "depth", f"frame_{frame:06d}.png"
            )
            self.rgb_paths.append(rgb_path)
            self.depth_iphone_paths.append(depth_iphone_path)

        logger.info(f"Loaded {self.name} with {len(self.rgb_paths)} frames.")

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def load_rgb(self, idx: int) -> np.ndarray:
        path = self.rgb_paths[idx]
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb

    def load_depth_iphone(self, idx: int, zero_as_nan: bool = True) -> np.ndarray:
        path = self.depth_iphone_paths[idx]
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
        if zero_as_nan:
            depth[depth == 0] = np.nan
        depth = depth / 1000.0  # mm to meters
        return depth.astype(np.float32)

    def load_intrinsics(self, idx: int) -> np.ndarray:
        path = osp.join(self.scene_dir, "iphone", "pose_intrinsic_imu.json")
        with open(path, "r") as f:
            pose_intrinc_imu = json.load(f)
        intrinsic = np.array(
            pose_intrinc_imu[f"frame_{self.idx_to_frame[idx]:06d}"]["intrinsic"]
        ).astype(np.float32)
        return intrinsic

    def load_pose(self, idx: int) -> np.ndarray:
        path = osp.join(self.scene_dir, "iphone", "pose_intrinsic_imu.json")
        with open(path, "r") as f:
            pose_intrinc_imu = json.load(f)
        pose = np.array(
            pose_intrinc_imu[f"frame_{self.idx_to_frame[idx]:06d}"]["aligned_pose"]
        ).astype(np.float32)
        return pose

    def load_precomputed_mde(
        self, idx: int, height: int = 720, width: int = 960
    ) -> np.ndarray:
        path = os.path.join(self.scene_dir, "dav3_mono", f"{height}x{width}")
        path = os.path.join(path, f"frame{idx:06d}_dav3_mono.npy")
        mde = np.load(path)
        return mde

    def __getitem__(
        self, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get the sample at index `idx` as (RGB, iPhone depth, intrinsics, pose).

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: RGB image,
                raw iPhone depth, camera intrinsics, and camera pose.
        """
        return (
            self.load_rgb(idx),
            self.load_depth_iphone(idx),
            self.load_intrinsics(idx),
            self.load_pose(idx),
        )
