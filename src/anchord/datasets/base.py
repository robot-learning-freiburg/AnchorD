import os.path as osp
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class BaseDataset(ABC):
    data_root: str

    def __post_init__(self) -> None:
        if not osp.isdir(self.data_root):
            raise ValueError(f"Data root {self.data_root} is not a valid directory.")

    @property
    def name(self) -> str:
        """
        Returns the name of the dataset class.

        Returns:
            _ (str): Name of the dataset class.
        """
        return self.__class__.__name__

    @property
    def tags(self) -> list[str]:
        """
        Returns tags associated with the dataset.

        Returns:
            _ (list[str]): List of tags.
        """
        tags = [self.name]

        if self.__class__.__name__ != self.name:
            tags.append(self.__class__.__name__)

        return tags

    @abstractmethod
    def __len__(self) -> int:
        """
        Returns the number of images in the dataset.

        Returns:
            _ (int): Number of images in the dataset.
        """
        ...

    @abstractmethod
    def __getitem__(
        self, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Gets the idx-th data sample from the dataset.

        Args:
            idx (int): Index of the data sample.

        Returns:
            _ (tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]): Tuple containing (1) RGB image, (2) raw depth image, (3) ground truth depth image and (4) foreground object mask.
        """
        ...

    def __iter__(
        self,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Creates an iterator over the dataset.

        Yields:
            _ (tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]): Tuple containing (1) RGB image, (2) raw depth image, (3) ground truth depth image and (4) foreground object mask.
        """
        for idx in range(len(self)):
            yield self[idx]

    @abstractmethod
    def load_precomputed_mde(
        self, idx: int, model: Literal["dav3_metric", "dav3_mono"]
    ) -> np.ndarray:
        """
        Loads the precomputed MDE depth map for the idx-th data sample.

        Args:
            idx (int): Index of the data sample.
            model (Literal["dav3_metric", "dav3_mono"]): Type of MDE model used for precomputation.

        Returns:
            _ (np.ndarray): Precomputed MDE depth map.
        """
        ...

    @abstractmethod
    def get_col_names(self) -> list[str]:
        """
        Get the sample identifier names, such as `["scene", "pose", "cam"]`
        or `["set", "scene", "frame"]`.

        Returns:
            _ (list[str]): List of attribute names.
        """
        ...

    @abstractmethod
    def get_col_vals(self, idx: int) -> list[str | int]:
        """
        Gets the attribute values of the idx-th frame from the dataset. These are the values for the attribute names returned by `get_col_names()`.

        Args:
            idx (int): Index of the data sample.

        Returns:
            _ (list[str | int]): List of attribute values.
        """
        ...

    @abstractmethod
    def load_intrinsics(self, idx: int) -> np.ndarray:
        """
        Loads the camera intrinsics for the idx-th data sample.

        Args:
            idx (int): Index of the data sample.
        Returns:
            _ (np.ndarray): Camera intrinsics matrix.
        """
        ...
