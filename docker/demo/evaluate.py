"""Run the authors' evaluator on SprayD for one method and keep what it normally discards.

The solver, the data loader, the metrics and the printed table are the authors' code. This wrapper only stores the
depth map of each frame (16-bit PNG, unit 0.1 mm), the error sums of each frame, computed from the full-precision
prediction, and the printed table, so that the table can be recomputed and compared later.
"""

import argparse
import contextlib
import csv
import io
import os
import time
from pathlib import Path

import cv2
import numpy as np

from research.evaluation.evaluator import create_config, create_evaluator

FIELDS = ["index", "scene", "pose", "cam", "seconds", "non_finite", "saturated"]
REGIONS = ("objects", "background", "full")
SUMS = ("n", "abs", "sq", "rel")
UNIT = 1e-4  # metres per PNG count


class LimitedDataset:
    """The first frames of a data set, for short trials."""

    def __init__(self, dataset, limit):
        self._dataset = dataset
        self._limit = limit

    def __len__(self):
        return min(self._limit, len(self._dataset))

    def __getitem__(self, idx):
        return self._dataset[idx]

    def __getattr__(self, name):
        return getattr(self._dataset, name)


def error_sums(pred, truth, mask):
    """Number of pixels and sums of |e|, e^2 and |e|/truth for each region."""
    valid = np.isfinite(pred) & np.isfinite(truth)
    out = {}
    for region, select in (("objects", mask), ("background", ~mask), ("full", np.ones_like(mask))):
        keep = valid & select
        t = truth[keep].astype(np.float64)
        err = np.abs(pred[keep].astype(np.float64) - t)
        out[f"{region}_n"] = int(keep.sum())
        out[f"{region}_abs"] = float(err.sum())
        out[f"{region}_sq"] = float((err**2).sum())
        out[f"{region}_rel"] = float((err / t).sum())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    data_dir = Path(os.environ["DATA_DIR"])
    results = Path(os.environ["RESULTS_DIR"])
    maps = results / "depth" / args.method
    maps.mkdir(parents=True, exist_ok=True)

    group = "anchord" if args.method == "anchord_no_smoothing" else args.method
    cfg = create_config(
        "../../configs",
        "config.yaml",
        [
            "dataset=sprayd",
            f"dataset.sprayd.data_root={data_dir / 'sprayd'}",
            f"method={args.method}",
            f"method.{group}.height=720",
            f"method.{group}.width=1280",
        ],
    )
    print(f"[demo] method {cfg.method.name}", flush=True)
    evaluator = create_evaluator(cfg)
    if args.limit > 0:
        evaluator.dataset = LimitedDataset(evaluator.dataset, args.limit)

    original = evaluator._eval_single
    columns = FIELDS + [f"{region}_{name}" for region in REGIONS for name in SUMS]
    with open(results / f"frames_{args.method}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        def recorded(idx):
            start = time.perf_counter()
            res = original(idx)
            seconds = time.perf_counter() - start
            scene, pose, cam = evaluator.dataset.get_col_vals(idx)
            finite = np.isfinite(res.depth_pred)
            counts = np.rint(np.where(finite, res.depth_pred, 0.0) / UNIT)
            row = {
                "index": idx,
                "scene": scene,
                "pose": pose,
                "cam": cam,
                "seconds": f"{seconds:.3f}",
                "non_finite": int((~finite).sum()),
                "saturated": int(((counts < 0) | (counts > 65535)).sum()),
            }
            row.update(error_sums(res.depth_pred, res.depth_gt, res.object_mask))
            writer.writerow(row)
            handle.flush()
            name = f"scene{scene:03d}_pose{pose:03d}_{cam}.png"
            cv2.imwrite(str(maps / name), np.clip(counts, 0, 65535).astype(np.uint16))
            return res

        evaluator._eval_single = recorded
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            evaluator.eval_all()
    print(printed.getvalue(), flush=True)
    (results / f"printed_{args.method}.txt").write_text(printed.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
