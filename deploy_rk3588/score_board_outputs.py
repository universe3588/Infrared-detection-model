#!/usr/bin/env python3
"""用统一口径给板端 float32 输出计算 IoU / Pd / Fa。

口径与 scripts/eval_pd_fa_unified.py 一致：
  - 若输出超出 [0, 1]，先做 sigmoid
  - 阈值 0.5
  - 连通域质心距离 < 3 判为命中

用法：
  python deploy_rk3588/score_board_outputs.py --pred deploy_rk3588/outputs/board_eval_nuaa/pred_fp16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]


def load_pred(path: Path, hw: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size != hw * hw:
        raise ValueError(f"{path} elems {arr.size} != {hw * hw}")
    return arr.reshape(hw, hw)


def update(pred_bin, gt_bin, state):
    pred = pred_bin.astype(np.uint8)
    gt = gt_bin.astype(np.uint8)
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    state["inter"] += inter
    state["union"] += union
    state["sample"].append(inter / union if union > 0 else 1.0)
    state["pixels"] += pred.size
    pred_props = measure.regionprops(measure.label(pred, connectivity=2))
    gt_props = measure.regionprops(measure.label(gt, connectivity=2))
    state["targets"] += len(gt_props)
    remaining = list(pred_props)
    for g in gt_props:
        gc = np.array(g.centroid)
        hit = None
        for i, p in enumerate(remaining):
            if float(np.linalg.norm(np.array(p.centroid) - gc)) < 3.0:
                hit = i
                state["hits"] += 1
                break
        if hit is not None:
            remaining.pop(hit)
    state["fa_pixels"] += sum(float(p.area) for p in remaining)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "deploy_rk3588" / "outputs" / "board_eval_nuaa"))
    ap.add_argument("--pred", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data = Path(args.data)
    pred_dir = Path(args.pred)
    ids = [x.strip() for x in (data / "ids.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    state = {"inter": 0.0, "union": 0.0, "sample": [], "pixels": 0, "targets": 0, "hits": 0, "fa_pixels": 0.0}
    raw_min, raw_max = 1e9, -1e9
    used_sigmoid = False
    for stem in ids:
        raw = load_pred(pred_dir / f"{stem}.f32", args.size)
        raw_min = min(raw_min, float(raw.min()))
        raw_max = max(raw_max, float(raw.max()))
        if raw.min() < 0.0 or raw.max() > 1.0:
            prob = 1.0 / (1.0 + np.exp(-raw.astype(np.float64)))
            used_sigmoid = True
        else:
            prob = raw
        pred = prob > args.thr
        gt = np.fromfile(data / "masks" / f"{stem}.bin", dtype=np.uint8).reshape(args.size, args.size) > 0
        update(pred, gt, state)

    summary = {
        "n_images": len(ids),
        "IoU": state["inter"] / state["union"] if state["union"] else 0.0,
        "nIoU": float(np.mean(state["sample"])) if state["sample"] else 0.0,
        "Pd": state["hits"] / state["targets"] if state["targets"] else 0.0,
        "Fa": state["fa_pixels"] / state["pixels"] if state["pixels"] else 0.0,
        "Fa_1e6": (state["fa_pixels"] / state["pixels"] * 1e6) if state["pixels"] else 0.0,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "sigmoid": used_sigmoid,
        "threshold": args.thr,
    }
    print(
        f"IoU={summary['IoU']:.4f}  nIoU={summary['nIoU']:.4f}  "
        f"Pd={summary['Pd']:.4f}  Fa={summary['Fa_1e6']:.2f}e-6  "
        f"n={summary['n_images']}  raw=[{raw_min:.3f},{raw_max:.3f}]  sigmoid={used_sigmoid}"
    )
    out = Path(args.out) if args.out else pred_dir / "score.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[save]", out)


if __name__ == "__main__":
    main()
