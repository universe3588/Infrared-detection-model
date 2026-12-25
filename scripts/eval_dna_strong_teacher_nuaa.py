#!/usr/bin/env python3
"""统一 256 口径复测：公开 DNA-Net 教师，以及用它重做出来的学生。

主结果看官方 50_50 测试集 214 张。
对照看两边测试集重叠、且都不在对方训练集里的 42 张。
本文 86 张测试集不作为这套教师的主结果，因为其中 44 张在官方训练集里。

用法：
  python scripts/eval_dna_strong_teacher_nuaa.py --student-ckpt PATH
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_dna_public_nuaa as dna_eval  # noqa: E402
import eval_l2sk_dna_256_quality as dna_student  # noqa: E402
import eval_l2sk_unified as l2sk  # noqa: E402


def read_ids(path: Path) -> set[str]:
    return {Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def leakfree_ids(data_root: Path, official: Path) -> list[str]:
    paper_test = read_ids(data_root / "test.txt")
    paper_train = read_ids(data_root / "trainval.txt")
    off_test = read_ids(official / "test.txt")
    off_train = read_ids(official / "train.txt")
    ids = sorted((paper_test & off_test) - paper_train - off_train)
    if len(ids) != 42:
        raise SystemExit(f"expected 42 leak-free ids, got {len(ids)}")
    return ids


def eval_student(model, ids, images, masks, device):
    metric = l2sk.UnifiedPDFA(3.0)
    for stem in ids:
        prob = dna_student.infer_dna(model, dna_student.dna_input(images / f"{stem}.png"), device)
        gt = dna_student.dna_gt(masks / f"{stem}.png")
        metric.update((prob > 0.5).astype(np.uint8), gt)
    return metric.summary()


def row_of(model, split, summary, ckpt):
    return {
        "model": model,
        "split": split,
        "n_images": int(summary["n_images"]),
        "IoU": summary["IoU"],
        "nIoU": summary["nIoU"],
        "Pd": summary["Pd"],
        "Fa_1e6": summary["Fa_1e6"],
        "ckpt": str(ckpt),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dna-root", default=str(ROOT / "DNANet"))
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST"))
    ap.add_argument("--public-ckpt", default=str(ROOT / "DNANet" / "result" / "public_nuaa" / "DNANet_resnet18_nuaa.pth.tar"))
    ap.add_argument("--student-ckpt", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "dna_strong_teacher"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_root = Path(args.data_root)
    images, masks = data_root / "images", data_root / "masks"
    official = ROOT / "DNANet" / "dataset" / "NUAA-SIRST" / "50_50"
    official_ids = sorted(read_ids(official / "test.txt"))
    leak_ids = leakfree_ids(data_root, official)
    public_ckpt = Path(args.public_ckpt)
    student_ckpt = Path(args.student_ckpt)
    for path in (public_ckpt, student_ckpt):
        if not path.is_file():
            raise SystemExit(f"missing {path}")

    teacher, _ = dna_eval.load_teacher(Path(args.dna_root), public_ckpt, device)
    student = dna_student.load_dna_student(
        Path(args.dna_root),
        ROOT / "Lightweight model comparison" / "L2SKNet",
        student_ckpt,
        str(device),
    )

    rows = []
    for split, ids in (("official_5050_test_214", official_ids), ("leakfree_42", leak_ids)):
        print(f"=== public_teacher / {split} n={len(ids)} ===", flush=True)
        rows.append(row_of("public_teacher", split, dna_eval.evaluate(teacher, ids, images, masks, device), public_ckpt))
        print(f"=== strong_student / {split} n={len(ids)} ===", flush=True)
        rows.append(row_of("strong_student", split, eval_student(student, ids, images, masks, device), student_ckpt))

    for row in rows:
        print(
            f"{row['model']:16s} {row['split']:24s} IoU={row['IoU']:.4f} nIoU={row['nIoU']:.4f} "
            f"Pd={row['Pd']:.4f} Fa={row['Fa_1e6']:.2f}e-6",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"dna_strong_teacher_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    latest = out_dir / "dna_strong_teacher_latest.csv"
    latest.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "dna_strong_teacher_latest.json").write_text(
        json.dumps({"created": stamp, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"[save] {latest}")


if __name__ == "__main__":
    main()
