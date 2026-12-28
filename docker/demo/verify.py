"""Recompute Table II from the saved depth maps and the SprayD files, and compare it with the paper.

Uses only NumPy and OpenCV, none of the authors' code. The limits were fixed before the first run:
  A  AnchorD: each of the nine values within max(0.002, 10 %) of the paper;
  B  the five other methods: each of the 45 values within max(0.003, 15 %);
  C  AnchorD has a lower error than each of the three baselines in all nine columns;
  D  the table recomputed here is within 0.0006 of the one that the authors' evaluator printed.
They apply to all frames and all methods. A run with LIMIT or METHODS shows its values and is not judged.
"""

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

FRAMES_IN_PAPER = 398
REGIONS = ("objects", "background", "full")
METRICS = ("MAE", "RMSE", "REL")
SUMS = ("n", "abs", "sq", "rel")
PAPER = {
    "anchord": (0.026, 0.045, 0.043, 0.010, 0.021, 0.013, 0.011, 0.025, 0.016),
    "anchord_no_smoothing": (0.025, 0.045, 0.042, 0.009, 0.021, 0.013, 0.011, 0.024, 0.016),
    "anchord_no_patches": (0.029, 0.050, 0.049, 0.010, 0.023, 0.014, 0.012, 0.027, 0.018),
    "sensor_inpainting": (0.050, 0.097, 0.087, 0.011, 0.092, 0.015, 0.015, 0.093, 0.023),
    "global_affine": (0.034, 0.052, 0.059, 0.020, 0.031, 0.028, 0.022, 0.034, 0.031),
    "depth_anything_v3_metric": (0.088, 0.106, 0.153, 0.079, 0.105, 0.102, 0.080, 0.106, 0.107),
}
BASELINES = ("sensor_inpainting", "global_affine", "depth_anything_v3_metric")


def frame_sums(folder, depth_png):
    truth = cv2.imread(str(folder / "depth_gt.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000.0
    mask = cv2.imread(str(folder / "object_mask.png"), cv2.IMREAD_UNCHANGED) > 0
    pred = cv2.imread(str(depth_png), cv2.IMREAD_UNCHANGED).astype(np.float64) * 1e-4
    valid = truth > 0
    rows = []
    for keep in (valid & mask, valid & ~mask, valid):
        err = pred[keep] - truth[keep]
        rows.append((keep.sum(), np.abs(err).sum(), (err**2).sum(), (np.abs(err) / truth[keep]).sum()))
    return np.array(rows, dtype=np.float64)


def table(sums):
    """Pooled MAE, RMSE, REL for the three regions, as nine numbers."""
    total = np.sum(sums, axis=0)
    n = total[:, 0]
    return np.stack([total[:, 1] / n, np.sqrt(total[:, 2] / n), total[:, 3] / n], axis=1).ravel()


def show(label, values):
    print(f"[demo] {label:<34}" + " ".join(f"{v:.4f}" for v in values))


def printed_table(path):
    """The nine numbers that the authors' evaluator printed, in the order of the paper."""
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words and words[0].lower() in REGIONS:
            values[words[0].lower()] = [float(w) for w in words[1:4]]
    return np.array([values[r] for r in REGIONS]).ravel()


def main():
    data = Path(os.environ["DATA_DIR"]) / "sprayd"
    results = Path(os.environ["RESULTS_DIR"])
    methods = os.environ.get("METHODS", "").split() or list(PAPER)
    requested_subset = int(os.environ.get("LIMIT") or 0) > 0 or not set(PAPER) <= set(methods)
    pooled, summary, frames, printed_ok = {}, {}, {}, {}
    print("[demo] columns: " + "; ".join(f"{r} {' '.join(METRICS)}" for r in REGIONS))
    for method, paper in PAPER.items():
        path = results / f"frames_{method}.csv"
        if method not in methods or not path.is_file():
            print(f"[demo] {method}: not run")
            continue
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        online = np.array([[[float(r[f"{g}_{s}"]) for s in SUMS] for g in REGIONS] for r in rows])
        saved = []
        for r in rows:
            scene, pose, cam = int(r["scene"]), int(r["pose"]), r["cam"]
            folder = data / f"scene{scene:03d}" / f"pose{pose:03d}" / cam
            saved.append(frame_sums(folder, results / "depth" / method / f"scene{scene:03d}_pose{pose:03d}_{cam}.png"))
        saved = np.array(saved)
        pooled[method] = table(online)
        show(f"{method}, paper", paper)
        show(f"  ours, {len(rows)} frames", pooled[method])
        show("  from the saved maps", table(saved))
        cams = np.array([r["cam"] for r in rows])
        by_camera = {}
        for cam in sorted(set(cams)):
            by_camera[cam] = table(online[cams == cam]).tolist()
            show(f"  {cam}, {int((cams == cam).sum())} frames", by_camera[cam])
        absolute, relative = (0.002, 0.10) if method == "anchord" else (0.003, 0.15)
        limit = np.maximum(absolute, relative * np.array(paper))
        misses = [
            f"{REGIONS[i // 3]} {METRICS[i % 3]}"
            for i in range(9)
            if not abs(pooled[method][i] - paper[i]) <= limit[i]
        ]
        non_finite = sum(int(r["non_finite"]) for r in rows)
        saturated = sum(int(r["saturated"]) for r in rows)
        frames[method] = len(rows)
        printed = printed_table(results / f"printed_{method}.txt")
        printed_ok[method] = bool(np.all(np.abs(np.array([pooled[method], table(saved)]) - printed) <= 0.0006))
        if len(rows) == FRAMES_IN_PAPER:
            print(f"[demo]   outside the limits: {', '.join(misses) or 'none'}")
        print(f"[demo]   non-finite pixels {non_finite}, saturated {saturated}")
        summary[method] = {
            "frames": len(rows),
            "paper": list(paper),
            "ours": pooled[method].tolist(),
            "from_saved_maps": table(saved).tolist(),
            "by_camera": by_camera,
            "misses": misses,
            "median_seconds": float(np.median([float(r["seconds"]) for r in rows])),
        }
    with open(results / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)

    if any(frames.get(m) != FRAMES_IN_PAPER for m in PAPER):
        done = ", ".join(f"{m} {n}" for m, n in frames.items()) or "none"
        print(f"[demo] frames per method: {done} (the paper: {FRAMES_IN_PAPER} for each of the six methods)")
        if requested_subset:
            print("[demo] RESULT: SUBSET, NOT JUDGED (you chose LIMIT or METHODS; the limits apply to the complete run)")
            return 0
        print("[demo] RESULT: FAIL (the complete run was asked for, but frames or methods are missing)")
        return 1

    outside = {m: summary[m]["misses"] for m in PAPER}
    better = {m: int(np.sum(pooled["anchord"] < pooled[m])) for m in BASELINES}
    checks = [
        ("A  AnchorD, nine values within max(0.002, 10 %)", not outside["anchord"]),
        ("B  other methods, 45 values within max(0.003, 15 %)", not any(outside[m] for m in PAPER if m != "anchord")),
        ("C  AnchorD better than " + ", ".join(f"{m} {n}/9" for m, n in better.items()), min(better.values()) == 9),
        ("D  recomputed table within 0.0006 of the printed one", all(printed_ok.values())),
    ]
    for label, passed in checks:
        print(f"[demo] {'PASS' if passed else 'FAIL'}  {label}")
    ok = all(passed for _, passed in checks)
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} (all {FRAMES_IN_PAPER} frames, six methods)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
