from __future__ import annotations

import logging
import os.path as osp
from dataclasses import dataclass, field
from glob import glob
from typing import Literal

import numpy as np

from .base import BaseDataset

logger = logging.getLogger(__name__)

type Cam = Literal["realsense", "kinect", "zed"]
ALL_CAMS: list[Cam] = ["realsense", "kinect", "zed"]

K_COLOR_ZED = np.array(
    [[529.20483, 0.0, 635.012], [0.0, 529.20483, 376.60583], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)

K_COLOR_KINECT = np.array(
    [
        [609.1403198242188, 0.0, 642.583251953125],
        [0.0, 609.1126708984375, 367.40484619140625],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


K_COLOR_REALSENSE = np.array(
    [
        [910.8588256835938, 0.0, 624.4297485351562],
        [0.0, 908.33544921875, 364.9638977050781],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


@dataclass
class SprayD(BaseDataset):
    all_frames: dict[int, dict[int, list[Cam]]] = field(
        init=False, default_factory=dict
    )
    scenePoseCam_to_idx: dict[tuple[int, int, Cam], int] = field(
        init=False, default_factory=dict
    )
    idx_to_scenePoseCam: dict[int, tuple[int, int, Cam]] = field(
        init=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self._parse_folder_structure()

        if len(self) == 0:
            raise ValueError(
                f"No valid data found in SprayD dataset at {self.data_root}."
            )

    def _parse_folder_structure(self) -> None:
        """
        Parse the folder structure of the SprayD dataset and verify the existence of required files.
        This method internally sets the mappings between (scene, pose, cam) and dataset indices.
        """
        self.all_frames = {}
        self.scenePoseCam_to_idx = {}
        self.idx_to_scenePoseCam = {}

        idx = 0
        for scene_dir in sorted(glob(osp.join(self.data_root, "scene*"))):
            if not osp.isdir(scene_dir):
                continue
            scene_num = int(osp.basename(scene_dir).replace("scene", ""))
            self.all_frames[scene_num] = {}

            for pose_dir in sorted(glob(osp.join(scene_dir, "pose*"))):
                if not osp.isdir(pose_dir):
                    continue
                pose_num = int(osp.basename(pose_dir).replace("pose", ""))

                self.all_frames[scene_num][pose_num] = []

                for cam in ALL_CAMS:
                    cam_dir = osp.join(pose_dir, cam)

                    if not osp.isdir(cam_dir):
                        continue

                    if not osp.isfile(osp.join(cam_dir, "rgb.png")):
                        logger.warning(
                            f"No rgb image found for scene {scene_num}, pose {pose_num}, camera {cam}."
                            "Skipping this camera."
                        )
                        continue

                    if not osp.isfile(osp.join(cam_dir, "depth_raw.png")):
                        logger.warning(
                            f"No raw depth image found for scene {scene_num}, pose {pose_num}, camera {cam}."
                            "Skipping this camera."
                        )
                        continue

                    if not osp.isfile(osp.join(cam_dir, "depth_gt.png")):
                        logger.warning(
                            f"No gt depth image found for scene {scene_num}, pose {pose_num}, camera {cam}."
                            "Skipping this camera."
                        )
                        continue

                    if not osp.isfile(osp.join(cam_dir, "object_mask.png")):
                        logger.warning(
                            f"No object mask found for scene {scene_num}, pose {pose_num}, camera {cam}."
                            "Skipping this camera."
                        )
                        continue

                    self.all_frames[scene_num][pose_num].append(cam)
                    self.scenePoseCam_to_idx[(scene_num, pose_num, cam)] = idx
                    self.idx_to_scenePoseCam[idx] = (scene_num, pose_num, cam)
                    idx += 1

        logger.info(
            f"Loaded SprayD dataset with {len(self)} samples across {len(self.scenes())} scenes."
        )

    def scenes(self) -> list[int]:
        """
        Get a list of available scenes in the dataset.

        Returns:
            _ (list[int]): list of scene numbers in ascending order.
        """
        return sorted(self.all_frames.keys())

    def poses(self, scene: int) -> list[int]:
        """
        Get a list of available poses for a specific scene.

        Args:
            scene (int): Scene number.

        Returns:
            _ list[int]: list of pose numbers in ascending order.
        """
        return sorted(self.all_frames[scene].keys())

    def cams(self, scene: int, pose: int) -> list[Cam]:
        """
        Get a list of available cameras for a specific scene and pose.

        Args:
            scene (int): Scene number.
            pose (int): Pose number.

        Returns:
            _ list[Cam]: list of camera types.
        """
        return self.all_frames[scene][pose]

    def __len__(self) -> int:
        return len(self.scenePoseCam_to_idx)

    def get_path(
        self,
        scene: int,
        pose: int,
        cam: Cam,
        typ: Literal["rgb", "depth_raw", "depth_gt", "object_mask"],
    ) -> str:
        """
        Get the file path for a specific data type in the dataset.

        Args:
            scene (int): Scene number.
            pose (int): Pose number.
            cam (Cam): Camera type.
            typ (Literal["rgb", "depth_raw", "depth_gt", "object_mask"]): Type of data to retrieve the path for.

        Returns:
            _ (str): File path for the specified data type.
        """
        cam_dir = osp.join(self.data_root, f"scene{scene:03d}", f"pose{pose:03d}", cam)

        match typ:
            case "rgb":
                path = osp.join(cam_dir, "rgb.png")
                if not osp.isfile(path):
                    raise FileNotFoundError(
                        f"No RGB image found for scene {scene}, pose {pose}, camera {cam}."
                    )
                return path
            case "depth_raw":
                path = osp.join(cam_dir, "depth_raw.png")
                if not osp.isfile(path):
                    raise FileNotFoundError(
                        f"No raw depth image found for scene {scene}, pose {pose}, camera {cam}."
                    )
                return path
            case "depth_gt":
                path = osp.join(cam_dir, "depth_gt.png")
                if not osp.isfile(path):
                    raise FileNotFoundError(
                        f"No ground truth depth image found for scene {scene}, pose {pose}, camera {cam}."
                    )
                return path
            case "object_mask":
                path = osp.join(cam_dir, "object_mask.png")
                if not osp.isfile(path):
                    raise FileNotFoundError(
                        f"No object mask found for scene {scene}, pose {pose}, camera {cam}."
                    )
                return path
            case _:
                raise ValueError(f"Unknown data type: {typ}")

    def load_rgb_by_scenePoseCam(self, scene: int, pose: int, cam: Cam) -> np.ndarray:
        """
        Load RGB image for a specific scene, pose, and camera.

        Args:
            scene (int): Scene number.
            pose (int): Pose number.
            cam (Cam): Camera type.

        Returns:
            _ (np.ndarray): Loaded RGB image as a numpy array of shape (H, W, 3).
        """
        import cv2

        rgb_path = self.get_path(scene, pose, cam, "rgb")
        bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        assert bgr is not None  # Make typechecker happy :)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb

    def load_rgb_by_idx(self, idx: int) -> np.ndarray:
        scene, pose, cam = self.idx_to_scenePoseCam[idx]
        return self.load_rgb_by_scenePoseCam(scene, pose, cam)

    def load_depth_raw_by_scenePoseCam(
        self, scene: int, pose: int, cam: Cam, zero_as_nan: bool = True
    ) -> np.ndarray:
        """
        Load raw depth image for a specific scene, pose, and camera.

        Args:
            scene (int): Scene number.
            pose (int): Pose number.
            cam (Cam): Camera type.
            zero_as_nan (bool): Replace missing depth values (zeros) with NaN. Default is `True`.

        Returns:
            _ (np.ndarray): Loaded raw depth image as a numpy array of shape (H, W) in meters.
        """
        import cv2

        depth_path = self.get_path(scene, pose, cam, "depth_raw")
        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        assert depth_raw is not None  # Make typechecker happy :)
        depth_raw = depth_raw.astype(np.float32) / 1000.0  # mm -> m

        if zero_as_nan:
            depth_raw[depth_raw == 0.0] = np.nan

        return depth_raw

    def load_depth_raw_by_idx(self, idx: int, zero_as_nan: bool = True) -> np.ndarray:
        scene, pose, cam = self.idx_to_scenePoseCam[idx]
        return self.load_depth_raw_by_scenePoseCam(scene, pose, cam, zero_as_nan)

    def load_depth_gt_by_scenePoseCam(
        self, scene: int, pose: int, cam: Cam, zero_as_nan: bool = True
    ) -> np.ndarray:
        """
        Load ground truth depth image for a specific scene, pose, and camera.

        Args:
            scene (int): Scene number.
            pose (int): Pose number.
            cam (Cam): Camera type.
            zero_as_nan (bool): Replace missing depth values (zeros) with NaN. Default is `True`.

        Returns:
            _ (np.ndarray): Loaded ground truth depth image as a numpy array of shape (H, W) in meters.
        """
        import cv2

        depth_path = self.get_path(scene, pose, cam, "depth_gt")
        depth_gt = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        assert depth_gt is not None  # Make typechecker happy :)
        depth_gt = depth_gt.astype(np.float32) / 1000.0  # mm -> m

        if zero_as_nan:
            depth_gt[depth_gt == 0.0] = np.nan

        return depth_gt

    def load_depth_gt_by_idx(self, idx: int, zero_as_nan: bool = True) -> np.ndarray:
        scene, pose, cam = self.idx_to_scenePoseCam[idx]
        return self.load_depth_gt_by_scenePoseCam(scene, pose, cam, zero_as_nan)

    def load_object_mask_by_scenePoseCam(
        self, scene: int, pose: int, cam: Cam
    ) -> np.ndarray:
        """
        Load object mask for a specific scene, pose, and camera.

        Args:
            scene (int): Scene number.
            pose (int): Pose number.
            cam (Cam): Camera type.
        Returns:
            _ (np.ndarray): Loaded object mask as a numpy array of shape (H, W) with True for foreground and False for background.
        """
        import cv2

        mask_path = self.get_path(scene, pose, cam, "object_mask")
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        assert mask is not None  # Make typechecker happy :)
        object_mask = (mask > 0).astype(np.bool_)

        return object_mask

    def load_object_mask_by_idx(self, idx: int) -> np.ndarray:
        scene, pose, cam = self.idx_to_scenePoseCam[idx]
        return self.load_object_mask_by_scenePoseCam(scene, pose, cam)

    def __getitem__(
        self, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load the RGB image, raw depth, ground-truth depth, and foreground mask for a sample.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            _ (tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]): RGB image with
                shape `(H, W, 3)`, raw and ground-truth depth maps in meters with
                shape `(H, W)` and missing values represented as NaN, and a boolean
                mask with shape `(H, W)` and True for foreground objects.
        """
        rgb = self.load_rgb_by_idx(idx)
        depth_raw = self.load_depth_raw_by_idx(idx)
        depth_gt = self.load_depth_gt_by_idx(idx)
        object_mask = self.load_object_mask_by_idx(idx)
        return rgb, depth_raw, depth_gt, object_mask

    def load_precomputed_mde(
        self, idx: int, model: Literal["dav3_mono", "dav3_metric"]
    ) -> np.ndarray:
        """
        Load precomputed monocular depth estimator(MDE) predictions from disk.

        Args:
            idx(int): Index of the sample to retrieve.
            model (Literal["dav3_mono", "dav3_metric"]): The MDE model used for precomputation.

        Returns:
            _ (np.ndarray): Loaded depth map as a 2D numpy array.
        """
        scene, pose, cam = self.idx_to_scenePoseCam[idx]
        depth_path = osp.join(
            self.data_root, model, f"scene{scene:02d}_pose{pose:02d}_{cam}_{model}.npy"
        )
        depth = np.load(depth_path)

        return depth

    def load_intrinsics(self, idx: int) -> np.ndarray:
        _, _, cam = self.idx_to_scenePoseCam[idx]
        match cam:
            case "zed":
                return K_COLOR_ZED
            case "kinect":
                return K_COLOR_KINECT
            case "realsense":
                return K_COLOR_REALSENSE
            case _:
                raise ValueError(f"Unknown camera type: {cam}")

    def get_col_names(self) -> list[str]:
        return ["scene", "pose", "cam"]

    def get_col_vals(self, idx: int) -> list[str | int]:
        return list(self.idx_to_scenePoseCam[idx])
