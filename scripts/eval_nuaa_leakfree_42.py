#!/usr/bin/env python3
"""在两边测试集重叠、且都不在对方训练集里的 42 张 NUAA 图上做同脚本对照。

模型：
  - 本文 DNA-Net 教师
  - 本文 DNA-Net 学生
  - 公开 DNA-Net ResNet-18
  - 同协议重训的 RepISD-Net（若 deploy 权重在本地）

用法：
  python scripts/eval_nuaa_leakfree_42.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_dna_public_nuaa as dna_eval  # noqa: E402
import eval_l2sk_dna_256_quality as dna_student  # noqa: E402
import eval_l2sk_unified as l2sk  # noqa: E402
import eval_repisd_256 as repisd_eval  # noqa: E402
from train_repisd_same_protocol import TEST_MEAN, TEST_STD  # noqa: E402


def read_ids(path: Path) -> set[str]:
    return {Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def leakfree_ids(data_root: Path, official_test: Path, official_train: Path) -> list[str]:
    paper_test = read_ids(data_root / "test.txt")
    paper_train = read_ids(data_root / "trainval.txt")
    off_test = read_ids(official_test)
    off_train = read_ids(official_train)
    ids = sorted((paper_test & off_test) - paper_train - off_train)
    if len(ids) != 42:
        raise SystemExit(f"expected 42 leak-free ids, got {len(ids)}")
    return ids


def eval_dna(model, ids, images, masks, device):
    return dna_eval.evaluate(model, ids, images, masks, device)


def eval_student(model, ids, images, masks, device):
    metric = l2sk.UnifiedPDFA(3.0)
    for stem in ids:
        img_path = images / f"{stem}.png"
        mask_path = masks / f"{stem}.png"
        prob = dna_student.infer_dna(model, dna_student.dna_input(img_path), device)
        gt = dna_student.dna_gt(mask_path)
        metric.update((prob > 0.5).astype(np.uint8), gt)
    return metric.summary()


def eval_repisd(model, ids, images, masks, device):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(TEST_MEAN, TEST_STD)])
    metric = l2sk.UnifiedPDFA(3.0)
    for stem in ids:
        img = Image.open(images / f"{stem}.png").convert("RGB").resize((256, 256), Image.BILINEAR)
        mask = Image.open(masks / f"{stem}.png").convert("L").resize((256, 256), Image.NEAREST)
        x = tf(img)[None].to(device)
        gt = (np.asarray(mask) > 127).astype(np.uint8)
        with torch.no_grad():
            pred = model(x)[:, 1:, :, :][0, 0].float().cpu().numpy()
        metric.update((pred > 0.5).astype(np.uint8), gt)
    return metric.summary()


def row_of(model, summary):
    return {
        "model": model,
        "n_images": int(summary["n_images"]),
        "IoU": summary["IoU"],
        "nIoU": summary["nIoU"],
        "Pd": summary["Pd"],
        "Fa_1e6": summary["Fa_1e6"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dna-root", default=str(ROOT / "DNANet"))
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "nuaa_leakfree_42"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--repisd-ckpt",
        default=str(ROOT / "results" / "ex04_baselines" / "repisd_retrain" / "NUAA-SIRST" / "deploy.pth.tar"),
    )
    args = ap.parse_args()

    device = torch.device(args.device)
    data_root = Path(args.data_root)
    images, masks = data_root / "images", data_root / "masks"
    official = ROOT / "DNANet" / "dataset" / "NUAA-SIRST" / "50_50"
    ids = leakfree_ids(data_root, official / "test.txt", official / "train.txt")

    dna_root = Path(args.dna_root)
    teacher_ckpt = dna_root / "result" / "NUAA-SIRST_DNANet_14_10_2026_11_07_43_wDS" / "mIoU__DNANet_NUAA-SIRST_epoch.pth.tar"
    student_ckpt = dna_root / "compress_runs" / "NUAA-SIRST_pipeline_20261029_181406" / "student_best.pth.tar"
    public_ckpt = dna_root / "result" / "public_nuaa" / "DNANet_resnet18_nuaa.pth.tar"
    repisd_ckpt = Path(args.repisd_ckpt)

    rows = []
    print(f"leak-free ids: {len(ids)} device={device}", flush=True)

    teacher, _ = dna_eval.load_teacher(dna_root, teacher_ckpt, device)
    rows.append(row_of("paper_teacher", eval_dna(teacher, ids, images, masks, device)))
    del teacher

    public, _ = dna_eval.load_teacher(dna_root, public_ckpt, device)
    rows.append(row_of("public_resnet18", eval_dna(public, ids, images, masks, device)))
    del public

    student = dna_student.load_dna_student(dna_root, ROOT / "Lightweight model comparison" / "L2SKNet", student_ckpt, str(device))
    rows.append(row_of("paper_student", eval_student(student, ids, images, masks, device)))
    del student

    if repisd_ckpt.is_file():
        rep = repisd_eval.load_deploy(repisd_ckpt, device)
        rows.append(row_of("repisd_retrain", eval_repisd(rep, ids, images, masks, device)))
        del rep
    else:
        print(f"[skip] missing RepISD retrain weight: {repisd_ckpt}", flush=True)

    for row in rows:
        print(
            f"{row['model']:18s} IoU={row['IoU']:.4f} nIoU={row['nIoU']:.4f} "
            f"Pd={row['Pd']:.4f} Fa={row['Fa_1e6']:.2f}e-6",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leakfree_42_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"nuaa_leakfree_42_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    latest = out_dir / "nuaa_leakfree_42_latest.csv"
    latest.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "nuaa_leakfree_42_latest.json").write_text(
        json.dumps({"created": stamp, "n_images": len(ids), "ids": ids, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"[save] {latest}")


if __name__ == "__main__":
    main()
