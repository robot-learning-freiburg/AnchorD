import json
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from glob import glob
from typing import Literal

import cv2
import numpy as np
from scipy.io import loadmat

from configs.config import ClearposeConfig
from anchord.datasets.base import BaseDataset
from research.datasets.clearpose_util import TEST_SET_MAPPING, CPSplit, CPTestset

logger = logging.getLogger(__name__)


@dataclass
class ClearPose(BaseDataset):
    _split: CPSplit = "new_background"
    sampled: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()

        valid = CPSplit.__value__.__args__
        if self._split not in valid:
            raise ValueError(
                f"Split must be one of {', '.join(valid)}. Got {self._split}."
            )
        if self.sampled:
            if self._split in ["train", "full"]:
                raise ValueError(
                    f"Sampling can only be done for test splits. Got '{self._split}'."
                )

            self._load_samples()
        else:
            self._parse_folder_structure()

        logger.info(
            f"Loaded ClearPose ({self._split} - {'sampled' if self.sampled else 'full'}). Parsed {len(self)} frames."
        )

    @property
    def split(self) -> CPSplit:
        return self._split

    @property
    def name(self) -> str:
        """
        Returns the name of the dataset class along with the test type.

        Returns:
            _ (str): Name of the dataset class with test type.
        """
        return f"{self.__class__.__name__}_{self._split}"

    @split.setter
    def split(self, value: CPSplit) -> None:
        valid = CPSplit.__value__.__args__
        if value not in valid:
            raise ValueError(f"Split must be one of {', '.join(valid)}. Got {value}.")
        self._split = value

        if self.sampled:
            if self._split in ["train", "full"]:
                raise ValueError(
                    f"Sampling can only be done for test splits. Got '{self._split}'."
                )

            self._load_samples()
        else:
            self._parse_folder_structure()

    def _parse_folder_structure(self) -> None:
        """
        Parse the frames corresponding to the selected test, training, or full split.
        This method internally sets the `self.all_frames`, `self.frame_to_idx` and `self.idx_to_frame` attributes of the class.

        Returns:
            None
        """
        self.all_frames: dict[int, dict[int, list[int]]] = {}
        self.frame_to_idx: dict[tuple[int, int, int], int] = {}
        self.idx_to_frame: dict[int, tuple[int, int, int]] = {}

        idx = 0

        scene_dirs = sorted(glob(os.path.join(self.data_root, "set*", "scene*")))
        for scene_dir in scene_dirs:
            set_ = int(scene_dir.split("/")[-2].replace("set", ""))
            scene = int(scene_dir.split("/")[-1].replace("scene", ""))

            if self._split == "train" and any(
                (
                    (
                        set_ in TEST_SET_MAPPING[test_set]
                        and scene in TEST_SET_MAPPING[test_set][set_]
                    )
                    for test_set in CPTestset.__value__.__args__
                )
            ):
                continue

            if self._split in TEST_SET_MAPPING and (
                set_ not in TEST_SET_MAPPING[self._split]
                or scene not in TEST_SET_MAPPING[self._split][set_]
            ):
                continue

            if set_ not in self.all_frames:
                self.all_frames[set_] = {}

            self.all_frames[set_][scene] = []
            for frame_path in sorted(glob(os.path.join(scene_dir, "*-color.png"))):
                frame_id = int(frame_path.split("/")[-1].replace("-color.png", ""))
                self.all_frames[set_][scene].append(frame_id)
                self.frame_to_idx[(set_, scene, frame_id)] = idx
                self.idx_to_frame[idx] = (set_, scene, frame_id)
                idx += 1

    def _load_samples(self) -> None:
        """
        Loads the sampled frames from the JSON file corresponding to the selected test type.
        This method internally sets the `self.all_frames`, `self.frame_to_idx` and `self.idx_to_frame` attributes of the class.

        Returns:
            None
        """
        path = os.path.join(self.data_root, "samples", f"{self._split}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Sample file not found at {path}. Please run `_sample()` method first to create the sample file."
            )

        with open(path, "r") as f:
            samples = json.load(f)

        self.all_frames = {}
        self.frame_to_idx = {}
        self.idx_to_frame = {}

        for idx, (set_, scene, frame) in enumerate(samples):
            if set_ not in self.all_frames:
                self.all_frames[set_] = {}
            if scene not in self.all_frames[set_]:
                self.all_frames[set_][scene] = []
            self.all_frames[set_][scene].append(frame)
            self.frame_to_idx[(set_, scene, frame)] = idx
            self.idx_to_frame[idx] = (set_, scene, frame)

    def _sample(self, seed: int = 1337) -> None:
        """
        Samples 2000 random frames from the current test set type and stores them in a JSON file.

        Args:
            seed (int): Random seed for reproducibility. Default is 1337.

        Returns:
            None
        """
        if self.sampled:
            raise ValueError(
                "Sampling requires the full dataset, initialized with `sampled=False`."
            )

        np.random.seed(seed)

        idx_samples = np.random.choice(len(self), size=2000, replace=False)
        samples = [self.idx_to_frame[idx] for idx in sorted(idx_samples)]

        path = os.path.join(self.data_root, "samples", f"{self._split}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(samples, f)
        logger.info(
            f"Saved {len(samples)} samples for test type '{self._split}' to {path}."
        )

    def __len__(self) -> int:
        """
        Returns:
            _ (int): Number of frames in the dataset.
        """
        return len(self.idx_to_frame)

    def sets(self) -> list[int]:
        """
        Returns:
            _ (list[int]): Available set IDs in the dataset.
        """
        return list(self.all_frames.keys())

    def scenes(self, set_id: int) -> list[int]:
        """
        Args:
            set_id (int): Set ID of the dataset.

        Returns:
            _ (list[int]): Available scene IDs in the dataset for the given set ID.
        """
        return list(sorted(self.all_frames[set_id].keys()))

    def frames(self, set_id: int, scene_id: int) -> list[int]:
        """
        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.

        Returns:
            _ (list[int]): Available frame IDs in the dataset for the given set and scene IDs.
        """
        return list(sorted(self.all_frames[set_id][scene_id]))

    def _validate(self, set_id: int, scene_id: int, frame_id: int) -> None:
        """
        Validate the input parameters.

        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.
            frame_id (int): Frame ID of the dataset.

        Returns:
            None

        Raises:
            ValueError: If any of the parameters are invalid.
        """
        if set_id not in self.all_frames:
            raise ValueError(f"Invalid set ID: {set_id}. Available sets: {self.sets()}")
        if scene_id not in self.all_frames[set_id]:
            raise ValueError(
                f"Invalid scene ID: {scene_id}. Available scenes: {self.scenes(set_id)}"
            )
        if frame_id not in self.all_frames[set_id][scene_id]:
            raise ValueError(
                f"Invalid frame ID: {frame_id}. Available frames: {self.frames(set_id, scene_id)}"
            )

    def get_path(
        self,
        set_id: int,
        scene_id: int,
        frame_id: int,
        typ: Literal["color", "depth", "depth_true", "label", "metadata"],
    ) -> str:
        scene_dir = os.path.join(self.data_root, f"set{set_id}", f"scene{scene_id}")
        match typ:
            case "color":
                return os.path.join(scene_dir, f"{frame_id:06d}-color.png")
            case "depth":
                return os.path.join(scene_dir, f"{frame_id:06d}-depth.png")
            case "depth_true":
                return os.path.join(scene_dir, f"{frame_id:06d}-depth_true.png")
            case "label":
                return os.path.join(scene_dir, f"{frame_id:06d}-label.png")
            case "metadata":
                return os.path.join(scene_dir, "metadata.mat")
            case _:
                raise ValueError(
                    f"Invalid type {typ}. Choose from 'color', 'depth', 'depth_true', 'label', or 'metadata'."
                )

    def load_rgb_by_id(self, set_id: int, scene_id: int, frame_id: int) -> np.ndarray:
        """
        Loads the color image from the clearpose dataset.
        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.
            frame_id (int): Frame ID of the dataset.

        Returns:
            _ (np.ndarray): Loaded color image in RGB mode.
        """
        self._validate(set_id, scene_id, frame_id)
        path = self.get_path(set_id, scene_id, frame_id, "color")
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"RGB image not found at path: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def load_rgb(self, idx: int) -> np.ndarray:
        set_id, scene_id, frame_id = self.idx_to_frame[idx]
        return self.load_rgb_by_id(set_id, scene_id, frame_id)

    def load_depth_raw_by_id(
        self,
        set_id: int,
        scene_id: int,
        frame_id: int,
        metric: bool = True,
        zero_as_nan: bool = True,
    ) -> np.ndarray:
        """
        Loads the raw depth image from the clearpose dataset.

        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.
            frame_id (int): Frame ID of the dataset.
            metric (bool): Return depth in meters when True (default); otherwise return stored depth values.
            zero_as_nan (bool): Replace zero values with NaN. Default is `True`.

        Returns:
            _ (np.ndarray): Floating-point raw depth image, in meters if `metric=True`.
        """
        self._validate(set_id, scene_id, frame_id)
        path = self.get_path(set_id, scene_id, frame_id, "depth")
        raw_depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw_depth is None:
            raise FileNotFoundError(f"Raw depth image not found at path: {path}")
        raw_depth = raw_depth.astype(np.float32)
        if zero_as_nan:
            raw_depth[raw_depth == 0] = np.nan

        if not metric:
            return raw_depth

        factor_depth = self.get_factor_depth(set_id, scene_id, frame_id)
        depth_m = raw_depth / factor_depth
        return depth_m

    def load_depth_raw(self, idx: int, zero_as_nan: bool = True) -> np.ndarray:
        set_id, scene_id, frame_id = self.idx_to_frame[idx]
        return self.load_depth_raw_by_id(
            set_id, scene_id, frame_id, zero_as_nan=zero_as_nan
        )

    def load_depth_gt_by_id(
        self,
        set_id: int,
        scene_id: int,
        frame_id: int,
        metric: bool = True,
        zero_to_nan: bool = True,
    ) -> np.ndarray:
        """
        Loads the ground-truth depth image from the clearpose dataset.

        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.
            frame_id (int): Frame ID of the dataset.
            metric (bool): Return depth in meters when True (default); otherwise return stored depth values.
            zero_to_nan (bool): Replace zero values with NaN. Default is `True`.

        Returns:
            _ (np.ndarray): Loaded ground-truth depth image (in meters if `metric=True`).
        """
        self._validate(set_id, scene_id, frame_id)
        path = self.get_path(set_id, scene_id, frame_id, "depth_true")
        depth_gt = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth_gt is None:
            raise FileNotFoundError(
                f"Ground-truth depth image not found at path: {path}"
            )

        depth_gt = depth_gt.astype(np.float32)

        if zero_to_nan:
            depth_gt[depth_gt == 0] = np.nan

        if not metric:
            return depth_gt

        factor_depth = self.get_factor_depth(set_id, scene_id, frame_id)
        depth_metric = depth_gt / factor_depth
        return depth_metric

    def load_depth_gt(self, idx: int, zero_to_nan: bool = True) -> np.ndarray:
        set_id, scene_id, frame_id = self.idx_to_frame[idx]
        return self.load_depth_gt_by_id(
            set_id, scene_id, frame_id, zero_to_nan=zero_to_nan
        )

    def load_label_img_by_id(
        self, set_id: int, scene_id: int, frame_id: int, binary: bool = True
    ) -> np.ndarray:
        """
        Loads the label image from the clearpose dataset.

        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.
            frame_id (int): Frame ID of the dataset.
            binary (bool): Return a boolean foreground mask when True (default);
                otherwise preserve the original label IDs.

        Returns:
            _ (np.ndarray): Boolean mask with True for nonzero foreground labels when
                `binary=True`, or the original label image when `binary=False`.
        """
        self._validate(set_id, scene_id, frame_id)
        path = self.get_path(set_id, scene_id, frame_id, "label")
        object_mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if object_mask is None:
            raise FileNotFoundError(f"Label image not found at path: {path}")
        if binary:
            object_mask = object_mask > 0
        return object_mask

    def load_label_img(self, idx: int, binary: bool = True) -> np.ndarray:
        set_id, scene_id, frame_id = self.idx_to_frame[idx]
        return self.load_label_img_by_id(set_id, scene_id, frame_id, binary=binary)

    def load_intrinsics_by_id(
        self, set_id: int, scene_id: int, frame_id: int
    ) -> np.ndarray:
        """
        Load the intrinsic matrix for the given set, scene, and frame IDs.

        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.
            frame_id (int): Frame ID of the dataset.

        Returns:
            _ (np.ndarray): Intrinsic matrix of shape (3, 3).
        """
        self._validate(set_id, scene_id, frame_id)
        path = self.get_path(set_id, scene_id, frame_id, "metadata")
        metadata = loadmat(path)
        return metadata[f"{frame_id:06d}"]["intrinsic_matrix"][0][0]

    def load_intrinsics(self, idx: int) -> np.ndarray:
        set_id, scene_id, frame_id = self.idx_to_frame[idx]
        return self.load_intrinsics_by_id(set_id, scene_id, frame_id)

    def get_factor_depth(self, set_id: int, scene_id: int, frame_id: int) -> float:
        """
        Load the depth conversion factor for the given set, scene, and frame IDs.

        Args:
            set_id (int): Set ID of the dataset.
            scene_id (int): Scene ID of the dataset.
            frame_id (int): Frame ID of the dataset.

        Returns:
            _ (float): Depth factor for the camera.
        """
        path = self.get_path(set_id, scene_id, frame_id, "metadata")
        metadata = loadmat(path)
        return metadata[f"{frame_id:06d}"]["factor_depth"][0][0][0][0]

    def __getitem__(
        self, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rgb = self.load_rgb(idx)
        depth_raw = self.load_depth_raw(idx)
        depth_gt = self.load_depth_gt(idx)
        object_mask = self.load_label_img(idx)
        return rgb, depth_raw, depth_gt, object_mask

    def __iter__(
        self,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        for idx in range(len(self)):
            yield self[idx]

    def load_precomputed_mde(
        self, idx: int, model: Literal["dav3_metric", "dav3_mono"]
    ) -> np.ndarray:
        """
        Loads the precomputed monocular depth estimator (MDE) depth map for the given frame index.

        Args:
            idx (int): Frame index in the dataset.
            model (Literal["dav3_metric", "dav3_mono"]): The MDE model used for precomputation.

        Returns:
            _ (np.ndarray): Loaded MDE depth map.
        """
        set_id, scene_id, frame_id = self.idx_to_frame[idx]
        depth_path = os.path.join(
            self.data_root,
            model,
            f"set{set_id:02d}_scene{scene_id:02d}_frame{frame_id:06d}_{model}.npy",
        )

        depth_mde = np.load(depth_path)

        return depth_mde

    def get_col_names(self) -> list[str]:
        """
        Returns the column names that uniquely identify a sample in the dataset.
        For ClearPose this is `["set", "scene", "frame"]`.

        Returns:
            _ (list[str]): Attribute names of a frame from the dataset.
        """
        return ["set", "scene", "frame"]

    def get_col_vals(self, idx: int) -> list[int]:
        """
        Gets the attribute values of the idx-th frame from the dataset. These are the values for the attribute names returned by `get_col_names()`.

        Args:
            idx (int): Index of the data sample.

        Returns:
            _ (list[int]): Set, scene, and frame IDs, in that order.
        """
        return list(self.idx_to_frame[idx])


def create_clearpose_dataset(cfg: ClearposeConfig) -> ClearPose:
    return ClearPose(
        data_root=cfg.data_root,
        _split=cfg.split,
        sampled=cfg.sampled,
    )
