#!/usr/bin/env python3
"""同一 256 测试尺寸下，复测 L2SKNet 与 DNA-Net 学生的 IoU / nIoU / Pd / Fa。

只推理，不训练。两边都用各自已有权重和各自的 256 输入预处理。
两边都缩放到 256，但各自的预测必须和同一套缩放对齐：
  DNA 用 PIL 缩放图像和掩膜，L2SK 用 cv2 缩放图像和掩膜。
不能把 cv2 预测直接对到 PIL 掩膜上，否则像素网格错位。
统一口径：threshold=0.5，连通域质心距离 < 3。

用法:
  python scripts/eval_l2sk_dna_256_quality.py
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
import eval_l2sk_unified as l2sk  # noqa: E402

DATASETS = (
    ("NUAA-SIRST", "NUAA-SIRST", "NUAA-SIRST_pipeline_20261029_181406"),
    ("NUDT-SIRST", "NUDT-SIRST", "NUDT-SIRST_pipeline_20261030_133454"),
    ("IRSTD-1K", "IRSTD-1k", "IRSTD-1k_pipeline_20261029_191747"),
    ("SIRST-V2", "SIRST-V2", "SIRST-V2_pipeline_20261029_200429"),
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _drop_modules(prefixes):
    doomed = [
        k for k in list(sys.modules)
        if k in prefixes or any(k == p or k.startswith(p + ".") for p in prefixes)
    ]
    for k in doomed:
        sys.modules.pop(k, None)


def _use_repo(repo: Path, other: Path):
    repo_s, other_s = str(repo), str(other)
    sys.path[:] = [p for p in sys.path if p not in (repo_s, other_s)]
    sys.path.insert(0, repo_s)
    _drop_modules(("model", "net", "loss", "utils"))


def load_dna_student(dna_root: Path, l2sk_root: Path, ckpt: Path, device: str):
    _use_repo(dna_root, l2sk_root)
    from model.load_param_data import load_param
    from model.model_DNANet import DNANet, Res_CBAM_block

    try:
        blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(str(ckpt), map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k.replace("module.", ""): v for k, v in state.items()}
    nb_filter = list(blob["nb_filter"])
    _, num_blocks = load_param("three", "resnet_18")
    model = DNANet(
        num_classes=1,
        input_channels=3,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=nb_filter,
        deep_supervision=True,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"DNA student missing keys: {missing[:8]}")
    if unexpected:
        print(f"[warn] DNA unexpected keys: {len(unexpected)}")
    return model.to(device).eval()


def dna_input(img_path: Path) -> torch.Tensor:
    img = Image.open(img_path).convert("RGB").resize((256, 256), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))[None, ...]


def dna_gt(mask_path: Path) -> np.ndarray:
    mask = Image.open(mask_path).convert("L").resize((256, 256), Image.NEAREST)
    return (np.asarray(mask) > 127).astype(np.uint8)


def l2sk_gt(mask_path: Path, hw) -> np.ndarray:
    gt = l2sk.load_mask(mask_path, hw)
    return cv2.resize(gt, (256, 256), interpolation=cv2.INTER_NEAREST)


def infer_dna(model, x, device) -> np.ndarray:
    with torch.no_grad():
        pred = model(x.to(device))
        if isinstance(pred, (list, tuple)):
            pred = pred[-1]
        prob = torch.sigmoid(pred)[0, 0].float().cpu().numpy()
    return np.asarray(prob, dtype=np.float32)


def infer_l2sk_256(net, img_path: Path, device) -> np.ndarray:
    gray = np.array(Image.open(img_path).convert("L"), dtype=np.float32) / 255.0
    gray256 = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(gray256)[None, None, ...]
    return l2sk_prob(net, x, device)


def l2sk_prob(net, x, device) -> np.ndarray:
    x = x.to(device)
    x_pad, h, w = l2sk.pad_to_multiple(x, 32)
    with torch.no_grad():
        prob = net(x_pad)
        if isinstance(prob, (list, tuple)):
            prob = prob[0]
        prob = prob[:, :, :h, :w].squeeze().float().cpu().numpy()
    return np.asarray(prob, dtype=np.float32)


def dataset_files(ds_l2sk, ds_rda, l2sk_root: Path, data_root: Path):
    rda = data_root / ds_rda
    local = l2sk_root / "data" / ds_l2sk
    images, masks = rda / "images", rda / "masks"
    idx = local / "img_idx" / f"test_{ds_l2sk}.txt"
    if not idx.is_file():
        idx = rda / "test.txt"
    ids = l2sk.list_ids(idx)
    return images, masks, ids


def eval_model(kind, model, ids, images, masks, device, thr, match_dist):
    metric = l2sk.UnifiedPDFA(match_dist)
    protocol = l2sk.UnifiedPDFA(match_dist)
    gt_mismatch = 0
    for stem in tqdm(ids, desc=kind, leave=False):
        img_p = l2sk.resolve_img(images, stem)
        mask_p = l2sk.resolve_mask(masks, stem)
        with Image.open(img_p) as im:
            w0, h0 = im.size
        gt_dna = dna_gt(mask_p)
        gt_l2 = l2sk_gt(mask_p, (h0, w0))
        if not np.array_equal(gt_dna, gt_l2):
            gt_mismatch += 1
        if kind == "dna":
            prob = infer_dna(model, dna_input(img_p), device)
            protocol_gt = gt_dna
        else:
            prob = infer_l2sk_256(model, img_p, device)
            protocol_gt = gt_l2
        pred = (prob > thr).astype(np.uint8)
        # 主口径：预测与同一缩放库得到的 256 掩膜对齐。
        metric.update(pred, protocol_gt)
        protocol.update(pred, gt_dna)
    summary = metric.summary()
    ious = metric.sample_ious
    summary["iou_std"] = float(np.std(ious)) if ious else 0.0
    summary["iou_median"] = float(np.median(ious)) if ious else 0.0
    summary["gt_resize_mismatch"] = gt_mismatch
    other = protocol.summary()
    summary["pil_gt_IoU"] = other["IoU"]
    summary["pil_gt_nIoU"] = other["nIoU"]
    summary["pil_gt_Pd"] = other["Pd"]
    summary["pil_gt_Fa_1e6"] = other["Fa_1e6"]
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dna-root", default=str(ROOT / "DNANet"))
    ap.add_argument("--l2sk-root", default=str(ROOT / "Lightweight model comparison" / "L2SKNet"))
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "l2sk_dna_256_quality"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--match-dist", type=float, default=3.0)
    ap.add_argument("--datasets", default="NUAA-SIRST,NUDT-SIRST,IRSTD-1K,SIRST-V2")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张，供冒烟")
    args = ap.parse_args()

    dna_root = Path(args.dna_root)
    l2sk_root = Path(args.l2sk_root)
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {x.strip() for x in args.datasets.split(",") if x.strip()}

    rows = []
    for ds_l2sk, ds_rda, run_name in DATASETS:
        if ds_l2sk not in want and ds_rda not in want:
            continue
        dna_ckpt = dna_root / "compress_runs" / run_name / "student_best.pth.tar"
        l2_ckpt = l2sk_root / "log" / ds_l2sk / "L2SKNet_UNet" / "best_miou.pth.tar"
        if not dna_ckpt.is_file():
            raise SystemExit(f"missing {dna_ckpt}")
        if not l2_ckpt.is_file():
            raise SystemExit(f"missing {l2_ckpt}")
        images, masks, ids = dataset_files(ds_l2sk, ds_rda, l2sk_root, data_root)
        if args.limit > 0:
            ids = ids[: args.limit]
        print(f"\n=== {ds_l2sk}  n={len(ids)}  device={args.device} ===", flush=True)
        _use_repo(l2sk_root, dna_root)
        net = l2sk.load_l2sk(l2sk_root, l2_ckpt, args.device)
        l2_s = eval_model("l2sk", net, ids, images, masks, args.device, args.thr, args.match_dist)
        del net
        dna = load_dna_student(dna_root, l2sk_root, dna_ckpt, args.device)
        dna_s = eval_model("dna", dna, ids, images, masks, args.device, args.thr, args.match_dist)
        del dna
        for model, summary, ckpt in (
            ("L2SKNet_UNet", l2_s, l2_ckpt),
            ("DNA-student", dna_s, dna_ckpt),
        ):
            row = {
                "dataset": ds_l2sk,
                "model": model,
                "n_images": int(summary["n_images"]),
                "IoU": summary["IoU"],
                "nIoU": summary["nIoU"],
                "iou_std": summary["iou_std"],
                "iou_median": summary["iou_median"],
                "Pd": summary["Pd"],
                "Fa": summary["Fa"],
                "Fa_1e6": summary["Fa_1e6"],
                "pil_gt_IoU": summary["pil_gt_IoU"],
                "pil_gt_nIoU": summary["pil_gt_nIoU"],
                "pil_gt_Pd": summary["pil_gt_Pd"],
                "pil_gt_Fa_1e6": summary["pil_gt_Fa_1e6"],
                "gt_resize_mismatch": summary["gt_resize_mismatch"],
                "ckpt": str(ckpt),
            }
            rows.append(row)
            print(
                f"  {model:14s} IoU={row['IoU']:.4f}  nIoU={row['nIoU']:.4f}  "
                f"Pd={row['Pd']:.4f}  Fa={row['Fa_1e6']:.2f}e-6  "
                f"std={row['iou_std']:.4f}",
                flush=True,
            )
        print(f"  GT resize mismatch images: {l2_s['gt_resize_mismatch']}", flush=True)
        _write(rows, out_dir, args, stamp=None)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _write(rows, out_dir, args, stamp=stamp)


def _write(rows, out_dir, args, stamp):
    stamp = stamp or "partial"
    csv_path = out_dir / f"l2sk_dna_256_quality_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    latest = out_dir / "l2sk_dna_256_quality_latest.csv"
    latest.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "l2sk_dna_256_quality_latest.json").write_text(
        json.dumps(
            {
                "created": stamp,
                "thr": args.thr,
                "match_dist": args.match_dist,
                "size": 256,
                "device": args.device,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[save] {csv_path}")
    print(f"[save] {latest}")


if __name__ == "__main__":
    main()
