# AnchorD: Metric Grounding of Monocular Depth Using Factor Graphs

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://anchord.cs.uni-freiburg.de/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.02667-b31b1b)](https://arxiv.org/abs/2605.02667)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

![AnchorD framework overview](assets/teaser.svg)

AnchorD grounds monocular depth predictions in raw sensor measurements using patch-wise affine alignment and factor graph optimization, without training.

## Installation

Use Python 3.12 and run the following commands from the repository root:

### JAX setup

AnchorD is based on JAX. For an NVIDIA GPU, install JAX with CUDA support before following any of the installation options below:

```bash
python -m pip install 'jax[cuda12]==0.7.1'
```

The example above works for CUDA 12. Choose the JAX CUDA version according to your NVIDIA driver compatibility; see the [JAX installation documentation](https://docs.jax.dev/en/latest/installation.html).

AnchorD uses JAX 64-Bit precision for optimization. Make sure to enable 64-Bit precision by setting the environment variable `JAX_ENABLE_X64=true` before running AnchorD.

**Note:** JAX preallocates most available GPU memory by default. You can disable this behavior setting the environment variable `XLA_PYTHON_CLIENT_PREALLOCATE=false` before running AnchorD.

### Use existing monocular depth predictions

If you already have monocular depth predictions, install AnchorD without the optional RGB inference dependencies:

```bash
python -m pip install -e .
```

This installation supports combining sensor depth with your existing monocular depth predictions.

### Estimate monocular depth from RGB images

To use AnchorD directly with RGB images, install the `rgb` extra. It includes the
core library and [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
for generating monocular depth predictions.

First, install PyTorch with CUDA support (our example uses CUDA 12.6), then install AnchorD:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[rgb]'
```

JAX runs AnchorD's optimization, while PyTorch runs Depth Anything 3.

### Reproduce the paper experiments

Complete the JAX and RGB inference setup above, then install the additional dependencies for running and evaluating the paper experiments:

```bash
python -m pip install -e '.[rgb,research]'
```

The `research` extra installs experiment dependencies used for reproducing the paper's experiments.

## Usage

AnchorD combines sensor measurements with either existing monocular depth predictions or predictions generated from an RGB image. Inputs must be spatially aligned, so corresponding pixels refer to the same scene point.

Provide sensor depth as a floating-point array of shape `(H, W)`, with values in
meters and missing or invalid measurements represented as `NaN`. The predicted
depth is returned in meters as a JAX array. Use `np.asarray(depth)` to convert it
to a NumPy array, as shown below.

### Predicting depth from sensor and monocular depth

```python
import cv2
import numpy as np

from anchord import AnchorD

sensor_depth = cv2.imread("/path/to/depth_raw.png", cv2.IMREAD_UNCHANGED)
sensor_depth = sensor_depth.astype(np.float32) / 1000.0  # Convert to meters
sensor_depth[sensor_depth == 0] = np.nan
height, width = sensor_depth.shape

mde_depth = cv2.imread("/path/to/depth_mde.png", cv2.IMREAD_UNCHANGED)
mde_depth = mde_depth.astype(np.float32)

anchord = AnchorD(width=width, height=height)
pred = anchord.predict(mde_depth=mde_depth, sensor_depth=sensor_depth)
pred_np = np.array(pred)
print(pred_np.shape)
```

### Predicting depth from sensor and RGB image

This workflow requires the `rgb` extra described in [Installation](#installation). Provide the RGB image as a uint8 NumPy array of shape `(H, W, 3)` in RGB channel order, matching the sensor depth dimensions.

```python
import cv2
import numpy as np

from anchord import AnchorD

sensor_depth = cv2.imread("/path/to/depth_raw.png", cv2.IMREAD_UNCHANGED)
sensor_depth = sensor_depth.astype(np.float32) / 1000.0  # Convert to meters
sensor_depth[sensor_depth == 0] = np.nan
height, width = sensor_depth.shape

bgr = cv2.imread("/path/to/rgb.png")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

anchord = AnchorD(width=width, height=height)
pred = anchord.predict_from_rgb(rgb=rgb, sensor_depth=sensor_depth)
pred_np = np.array(pred)
print(pred_np.shape)
```


## SprayD Dataset

SprayD is a novel, dense depth-completion evaluation dataset. It contains RGB images, raw sensor depth, ground-truth depth, and foreground object masks, organized by scene, camera pose, and camera type (RealSense, Kinect, or
ZED).

### Download and Dataset Structure

You can download the SprayD dataset [here](https://anchord.cs.uni-freiburg.de/sprayd).
SprayD has the following directory structure:

```text
sprayd/
├─── scene001/
│   ├── pose001/
│   │   ├── realsense/
│   │   │   ├── rgb.png
│   │   │   ├── depth_raw.png
│   │   │   ├── depth_gt.png
│   │   │   └── object_mask.png
│   │   ├── kinect/
│   │   │   └── ...
│   │   └── zed/
│   │       └── ...
│   └── ...
└── scene002/
    └── ...
```

Each sample contains an RGB image, raw sensor depth, ground-truth depth, and a foreground object mask, stored as PNG files. Depth values are stored in millimeters, with zero indicating missing measurements. Nonzero mask values indicate foreground objects.

### Dataset Loader

Besides the raw data, we also provide an easy-to-use dataset loader that loads and preprocesses the data (e.g. converting depth from millimeters to meters and representing missing depth values as `NaN`):

```python
from anchord.datasets import SprayD
sprayd = SprayD(data_root="/path/to/sprayd")
```

You can now iterate over the dataset to access the RGB image, raw sensor depth, ground-truth depth, and object mask for each dataset sample:

```python
for rgb, depth_raw, depth_gt, object_mask in sprayd:
    # process the data
    ...
```

Alternatively, you can query the dataset by either a given dataset index or by scene, pose, and camera type:

```python
depth_raw = sprayd.load_depth_raw_by_idx(0)
depth_raw = sprayd.load_depth_raw_by_scenePoseCam(
    scene=1, pose=1, cam="realsense",
)
```

## Reproduce the paper results

The evaluation scripts run from the repository checkout and require the `rgb` and `research` extras described in [Installation](#installation).

### Quantitative Results

#### SprayD Evaluation

At first, precompute the monocular depth predictions for all SprayD samples:

```bash
python -m research.precompute_depth --sprayd --sprayd_root /path/to/sprayd
```

Next, run the evaluation script to compute the metrics for all methods:

```bash
bash scripts/run_experiment_sprayd.sh all /path/to/sprayd
```

You can inspect the method settings in `configs/method/` or replace `all` with `anchord` to evaluate only AnchorD.

#### ClearPose Evaluation

First, download the ClearPose dataset using the link from its [official repository](https://github.com/opipari/ClearPose).

We sample 2,000 frames per test split for evaluation. To reproduce our sampling procedure run:

```bash
python -m scripts.generate_clearpose_samples /path/to/clearpose
```

Next, precompute the monocular depth predictions for all sampled ClearPose frames and run the evaluation script to compute the metrics for all methods:

```bash
python -m research.precompute_depth --clearpose --cp_root /path/to/clearpose
bash scripts/run_experiment_cp.sh all all /path/to/clearpose
```

The first `all` selects all evaluation methods; the second selects all six ClearPose test splits. Replace them with a specific method and split, such as `anchord new_background`, to evaluate only that combination.

### ScanNet++ 3D Visualization

Download scene `88cf747085` from [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/),
including iPhone RGB, LiDAR depth, poses, and intrinsics. Use the
[official ScanNet++ toolkit](https://github.com/scannetpp/scannetpp#iphone) to extract RGB and depth frames.

Run from the repository root using the paper experiment dependencies:

```bash
bash scripts/prepare_pointclouds.sh /path/to/scannetpp
bash scripts/merge_views.sh /path/to/scannetpp
```

The scripts generate and merge point clouds from iPhone LiDAR, DepthAnything 3 metric, and AnchorD using the paper's one-, four-, and 35-view selections.
RGB- and gradient-colored PLY files are saved to `data/scannetpp/combined/` and can be opened with Open3D, CloudCompare or any other 3D viewer of your choice.

## Citation

If you use AnchorD in your research, please cite the following paper.

```bibtex
@inproceedings{dorer2026anchord,
  title={{AnchorD}: Metric Grounding of Monocular Depth Using Factor Graphs},
  author={Simon Dorer and Martin B\"uchner and Nick Heppert and Abhinav Valada},
  booktitle={2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year={2026},
  eprint={2605.02667},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2605.02667}
}
```

## License

AnchorD code is licensed under [GNU GPL version 3 only](LICENSE) (`GPL-3.0-only`). Third-party dependencies, pretrained weights, and datasets
retain their respective licenses.
