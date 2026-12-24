#!/usr/bin/env python3
"""同一 L2SKNet 权重下，对照三套 IoU 口径。

1. original: 原图推理，原分辨率阈值 0.5 后算 IoU（当前 Table V）
2. official_resize: 原图推理后，按官方 cal_metrics 把概率图和掩膜缩放到
   256（IRSTD-1K 为 512），再阈值 0.5 算 IoU
3. input256: 输入先缩放到 256，在 256 上推理并算 IoU（与 DNA-Net 主表测试尺寸对齐）

用法:
  python scripts/eval_l2sk_metric_protocols.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_l2sk_unified as base  # noqa: E402

DATASETS = base.DATASETS


def official_side(dataset: str) -> int:
    return 512 if dataset == "IRSTD-1K" else 256


def iou_update(state, pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    state["inter"] += inter
    state["union"] += union
    state["sample"].append(inter / union if union > 0 else 1.0)


def summarize(state):
    return {
        "IoU": state["inter"] / state["union"] if state["union"] else 0.0,
        "nIoU": float(np.mean(state["sample"])) if state["sample"] else 0.0,
        "n_images": float(len(state["sample"])),
    }


def new_state():
    return {"inter": 0.0, "union": 0.0, "sample": []}


def infer_prob(net, x, device):
    x = x.to(device)
    x_pad, h, w = base.pad_to_multiple(x, 32)
    with torch.no_grad():
        prob = net(x_pad)
        if isinstance(prob, (list, tuple)):
            prob = prob[0]
        prob = prob[:, :, :h, :w].squeeze().float().cpu().numpy()
    return np.asarray(prob, dtype=np.float32)


def eval_dataset(net, ds_l2sk, ds_rda, l2sk_root, data_root, device, thr):
    rda = data_root / ds_rda
    local = l2sk_root / "data" / ds_l2sk
    if (rda / "images").is_dir():
        images, masks = rda / "images", rda / "masks"
        idx = local / "img_idx" / f"test_{ds_l2sk}.txt"
        if not idx.is_file():
            idx = rda / "test.txt"
    else:
        images, masks = local / "images", local / "masks"
        idx = local / "img_idx" / f"test_{ds_l2sk}.txt"
    ids = base.list_ids(idx)
    side = official_side(ds_l2sk)
    states = {k: new_state() for k in ("original", "official_resize", "input256")}

    for stem in tqdm(ids, desc=ds_l2sk, leave=False):
        img_p = base.resolve_img(images, stem)
        mask_p = base.resolve_mask(masks, stem)
        x = base.load_gray_tensor(img_p)
        h0, w0 = int(x.shape[2]), int(x.shape[3])
        gt = base.load_mask(mask_p, (h0, w0))

        prob = infer_prob(net, x, device)
        iou_update(states["original"], prob > thr, gt)

        prob_r = cv2.resize(prob, (side, side), interpolation=cv2.INTER_LINEAR)
        gt_r = cv2.resize(gt, (side, side), interpolation=cv2.INTER_NEAREST)
        iou_update(states["official_resize"], prob_r > thr, gt_r)

        gray = np.array(Image.open(img_p).convert("L"), dtype=np.float32) / 255.0
        gray256 = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_LINEAR)
        gt256 = cv2.resize(gt, (256, 256), interpolation=cv2.INTER_NEAREST)
        x256 = torch.from_numpy(gray256)[None, None, ...]
        prob256 = infer_prob(net, x256, device)
        iou_update(states["input256"], prob256 > thr, gt256)

    row = {"dataset": ds_l2sk, "official_side": side, "n_images": len(ids)}
    for name, state in states.items():
        s = summarize(state)
        row[f"{name}_IoU"] = s["IoU"]
        row[f"{name}_nIoU"] = s["nIoU"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2sk-root", default=str(ROOT / "Lightweight model comparison" / "L2SKNet"))
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "l2sk_metric_protocols"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--datasets", default="NUAA-SIRST,NUDT-SIRST,IRSTD-1K,SIRST-V2")
    args = ap.parse_args()

    l2sk_root = Path(args.l2sk_root)
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {x.strip() for x in args.datasets.split(",") if x.strip()}

    rows = []
    for ds_l2sk, ds_rda in DATASETS:
        if ds_l2sk not in want:
            continue
        ckpt = l2sk_root / "log" / ds_l2sk / "L2SKNet_UNet" / "best_miou.pth.tar"
        if not ckpt.is_file():
            raise SystemExit(f"missing {ckpt}")
        print(f"\n=== {ds_l2sk} ===", flush=True)
        net = base.load_l2sk(l2sk_root, ckpt, args.device)
        row = eval_dataset(net, ds_l2sk, ds_rda, l2sk_root, data_root, args.device, args.thr)
        row["ckpt"] = str(ckpt)
        rows.append(row)
        print(
            "  original IoU={original_IoU:.4f}  official_resize IoU={official_resize_IoU:.4f}  "
            "input256 IoU={input256_IoU:.4f}".format(**row),
            flush=True,
        )
        del net

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"l2sk_metric_protocols_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    latest = out_dir / "l2sk_metric_protocols_latest.csv"
    latest.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "l2sk_metric_protocols_latest.json").write_text(
        json.dumps({"created": stamp, "thr": args.thr, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[save] {csv_path}")
    print(f"[save] {latest}")


if __name__ == "__main__":
    main()
