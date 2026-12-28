---
venue: IROS
year: 2026
repo: robot-learning-freiburg__AnchorD
url: https://github.com/robot-learning-freiburg/AnchorD
commit: 040d835
paper: "AnchorD: Metric Grounding of Monocular Depth Using Factor Graphs"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (fetch_data.sh, run_demo.sh, demo/evaluate.py, demo/verify.py)
base_image: python:3.12-slim-bookworm
gpu_required: "yes"
data: "downloaded: SprayD, complete (authors' site, 0.6 GB, 398 frames); Depth Anything 3 mono and metric weights (Hugging Face, 2 x 1.3 GB, Apache-2.0, ungated)"
demo: runs the authors' evaluator for the six methods of Table II on all SprayD frames, saves every depth map, then recomputes the table with separate code and compares it with the paper
run_command: docker build -t osrr/robot-learning-freiburg__anchord:demo . && docker/fetch_data.sh data && docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/data:/data" osrr/robot-learning-freiburg__anchord:demo
result: success
result_detail: "Table II (SprayD, all 398 frames, 3 cameras, 6 methods): 53 of 54 values equal the paper to three decimals, the other differs by 0.001; AnchorD full image MAE 0.011 m, RMSE 0.025 m, REL 0.016 as in the paper, better than the three baselines in all 9 columns. Table III (ClearPose) and ScanNet++ not run"
fixes: "the README link to SprayD gives a 404, the zip linked on the project page is used; CUDA libraries pinned to the versions of torch 2.8.0+cu126 so that JAX and torch share them; weights pinned by revision; no upstream file changed"
image_size: 10.7 GB
build_minutes: 18
work_minutes: 112
date: "2026-12-28"
---

## Summary

AnchorD completes sensor depth without training: it fits a monocular depth map (Depth Anything 3) to the raw sensor depth, with one scale and bias per image patch, in a factor graph solved on the GPU. We ran the authors' code on their complete SprayD set and obtained Table II of the paper almost digit for digit, for AnchorD, its two ablations and the three baselines. A second computation from the saved depth maps, with none of the authors' code, gives the same table.

## Repository

Python library (`src/anchord`) plus the paper experiments (`research/`, `configs/`, `scripts/`). One commit, one branch, no issues or pull requests on 28 Dec 2026. No training code. GPL-3.0; the weights are Apache-2.0.

## Steps

1. Paper: arXiv 2605.02667. The numbers of Table II were read in the text and in the page image. The criterion was written to a file before the first run, and not changed:
   - A: the nine AnchorD values within max(0.002, 10 %) of the paper;
   - B: the 45 other values within max(0.003, 15 %);
   - C: AnchorD better than each of the three baselines in all nine columns;
   - D: our own metric code within 0.0006 of the authors' printed table.
2. Data: `https://anchord.cs.uni-freiburg.de/sprayd` (README) gives a 404. The project page links `/datasets/sprayd.zip`, which works (575,575,625 bytes, 398 frames, the number in the paper).
3. Image: Python 3.12, `torch==2.8.0+cu126`, `jax[cuda12]==0.7.1` and the extras `rgb` and `research`, as in the README. The first build was stopped by us: installed alone, cuDNN pulled a cuBLAS newer than the one torch pins. The versions are now fixed first. The second build passed.
4. Trial with 3 frames and two methods, to check the chain and the time (its pooled values are outside the limits, as expected from 3 frames; the demo of that day printed `FAIL` for any subset; it now says that a subset is not judged).
5. Full run, once: 77 minutes, `--cpus=2 --memory=24g`, RTX 3090 on a shared computer. `docker/demo/evaluate.py` calls the authors' `Evaluator` with the settings of `scripts/run_experiment_sprayd.sh`; it adds only the storage of each depth map (16-bit PNG, 0.1 mm) and of the error sums of each frame.

## Result

Authors' evaluator, 398 frames, MAE [m] / RMSE [m] / REL. Where only one triple is given, paper and replication are equal:

| Method | Objects | Background | Full |
|---|---|---|---|
| AnchorD | 0.026 / 0.045 / 0.043 | 0.010 / 0.021 / 0.013 | 0.011 / 0.025 / 0.016 |
| AnchorD, no smoothing | 0.025 / 0.045 / 0.042 | 0.009 / 0.021 / **0.012** (paper 0.013) | 0.011 / 0.024 / 0.016 |
| AnchorD, no patches | 0.029 / 0.050 / 0.049 | 0.010 / 0.023 / 0.014 | 0.012 / 0.027 / 0.018 |
| Inpainting | 0.050 / 0.097 / 0.087 | 0.011 / 0.092 / 0.015 | 0.015 / 0.093 / 0.023 |
| Global affine | 0.034 / 0.052 / 0.059 | 0.020 / 0.031 / 0.028 | 0.022 / 0.034 / 0.031 |
| Depth Anything 3 metric | 0.088 / 0.106 / 0.153 | 0.079 / 0.105 / 0.102 | 0.080 / 0.106 / 0.107 |

- A, B, C and D passed. Largest difference between our metric code and the authors' printed values: 0.0005, which is their rounding. No non-finite pixel in any prediction.
- By camera (AnchorD, MAE on objects): RealSense 0.019 m, Kinect 0.031 m, ZED 0.032 m. The paper gives no values by camera.
- On the background, inpainting is close to AnchorD in MAE (0.0110 against 0.0096 m), and better on the Kinect (0.0089 against 0.0107) and ZED frames (0.0076 against 0.0091). On the ZED frames this also holds for the full image (0.0092 against 0.0106). The gain of AnchorD in the pooled background values comes from the RealSense frames; on objects it is better for all three cameras.
- Repeatability: the 3 trial frames, solved again in the full run, differ by at most 0.013 % in summed absolute error. The full run was repeated for this branch, see the last section.
- Median time per frame, with data loading and metrics: AnchorD 3.2 s, no smoothing 2.9 s, no patches 1.4 s (shared host, only indicative).

```
[demo] anchord, paper                    0.0260 0.0450 0.0430 0.0100 0.0210 0.0130 0.0110 0.0250 0.0160
[demo]   ours, 398 frames                0.0256 0.0452 0.0431 0.0096 0.0210 0.0129 0.0112 0.0246 0.0160
[demo]   from the saved maps             0.0256 0.0452 0.0431 0.0096 0.0210 0.0129 0.0112 0.0246 0.0160
[demo] anchord better than sensor_inpainting in 9 of 9 columns
[demo] anchord better than global_affine in 9 of 9 columns
[demo] anchord better than depth_anything_v3_metric in 9 of 9 columns
[demo] RESULT: PASS (all 398 frames, six methods, limits and order)
```

## How to reproduce

An NVIDIA GPU is needed (the evaluator asks JAX for a GPU). About 7 GB of downloads and 15 GB of disk beside the build cache.

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/robot-learning-freiburg__AnchorD.git
cd robot-learning-freiburg__AnchorD
docker build -t osrr/robot-learning-freiburg__anchord:demo .
mkdir -p data && docker/fetch_data.sh data
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/data:/data" osrr/robot-learning-freiburg__anchord:demo
```

Shorter: `-e METHODS="anchord"`, `-e LIMIT=9` (first frames only; prints the values, is not judged). Results: `data/results/summary.json`, `frames_<method>.csv` (error sums of each frame) and `depth/<method>/*.png`. `python docker/demo/verify.py` repeats only the check, inside the image.

## Limitations / notes

- **ClearPose (Table III) was not run.** The data are public on Dropbox, but the `robots.txt` of Dropbox excludes automatic clients from `/scl/` links, so we stopped there. The paper samples 2000 random frames for each split; the repository has the sampling script but not the list of frames.
- ScanNet++ (Fig. 8) needs an account and was not run. The sensitivity plot (Fig. 9) was not run.
- The paper gives one set of weights and thresholds. `configs/method/anchord_no_patches.yaml` has its own (sensor 1.73, MDE 0.55, slope 8.24, thresholds 0.0103 and 0.0121). With these the row of the paper is obtained.
- The paper sets the Gaussian width equal to the patch size. For ClearPose, `scripts/run_experiment_cp.sh` changes the patch size to 48 and leaves the width at 64. Is that the setting behind Table III? Not checked.
- The metrics are pooled over all pixels of all frames, not averaged over images; the paper does not say which.
- Depth Anything 3 leaves most of its dependencies unpinned, so a later build may install other versions.

## Reviewer note (2026-12-28)

- All 54 values of Table II were recomputed with separate code from the 2388 saved depth maps and the SprayD ground truth (398 frames: 132 RealSense, 133 Kinect, 133 ZED). They equal the table above, and 53 of them equal the paper to three decimals. The paper's values were read again in its text.
- The criterion file (08:08) is older than the first run (trial with 3 frames, 08:36). The full run ended at 09:53 with exit code 0.
- The variant without smoothing is slightly better than the full method in all nine columns before rounding (for example MAE 0.0108 against 0.0112 m on the full image). The rounded values of the paper show the same tendency; "best" in this log refers only to the three baselines.
- The per-camera background values were confirmed: inpainting has the lower MAE on the Kinect and ZED frames.
- The README link to SprayD still answered 404 on this date, and the zip linked on the project page answered 200.

## Test of this branch

2026-12-28, same computer (RTX 3090, shared), `--cpus=2 --memory=24g`.

- **Complete run, repeated** with the scripts of this branch, from the raw SprayD files (the Depth Anything 3 maps were computed again): 105 minutes, all four criteria passed. The 54 values are the same as in the first run to four decimals (largest difference 9e-7). The depth maps of the three baselines and of the variant without patches are identical in all 398 frames. Those of AnchorD and of the variant without smoothing differ slightly, by at most 0.009 m in single pixels and 0.5 % in the summed error of one frame.
- The image of this test was made from the image of the first run, with only the files of this branch copied again. The build steps in the `Dockerfile` are the same; it was not built again from zero.
- **Changes in the scripts since the first run**: the demo prints each criterion (A to D) and also saves the authors' printed table, to check D. A run with `LIMIT` or `METHODS` now ends with `SUBSET, NOT JUDGED` (tested with 2 frames and 2 methods) instead of `FAIL`. The limits for the complete run are unchanged. A complete run with missing frames still fails (tested).
- **README installation**: in a separate container, the commands of the README in their own order (JAX, PyTorch, then the extras) work. JAX first brings newer CUDA libraries, and PyTorch then replaces them with its own versions: the same ones as in our `Dockerfile`. `pip check` finds no conflict, and three frames solved on the GPU gave error sums within 0.1 % of the first run. The pinned versions in our `Dockerfile` are needed only because of our order of installation, to save downloads.
- The authors' own `scripts/run_experiment_sprayd.sh sensor_inpainting` prints the same row as the demo.
- **Settings for ClearPose**, read from the configuration that `scripts/run_experiment_cp.sh` builds: patch size 48, `gaussian_sigma` 64. For SprayD: 64 and 64.
