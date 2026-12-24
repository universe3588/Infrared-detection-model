#!/usr/bin/env python3
"""NUAA 权重的同协议零样本迁移，只推理、不训练。

源模型：
  - NUAA DNA 学生
  - NUAA L2SKNet
  - NUAA DNA 教师

测试：
  - 源域 NUAA-SIRST，作为迁移前对照
  - NUDT-SIRST、IRSTD-1K、SIRST-V2

全部缩放到 256x256。DNA 用 PIL 缩放，L2SK 用 cv2 缩放，
预测与同一缩放库得到的掩膜对齐。
threshold=0.5，连通域质心距离 < 3。

用法:
  python scripts/eval_nuaa_zeroshot_256.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_l2sk_dna_256_quality as q  # noqa: E402
import eval_l2sk_unified as l2sk  # noqa: E402

DATASETS = (
    ("NUAA-SIRST", "NUAA-SIRST"),
    ("NUDT-SIRST", "NUDT-SIRST"),
    ("IRSTD-1K", "IRSTD-1k"),
    ("SIRST-V2", "SIRST-V2"),
)

TEACHER_CKPT = Path("result") / "NUAA-SIRST_DNANet_14_10_2026_11_07_43_wDS" / "mIoU__DNANet_NUAA-SIRST_epoch.pth.tar"
STUDENT_CKPT = Path("compress_runs") / "NUAA-SIRST_pipeline_20261029_181406" / "student_best.pth.tar"
L2SK_CKPT = Path("log") / "NUAA-SIRST" / "L2SKNet_UNet" / "best_miou.pth.tar"


def load_dna_teacher(dna_root: Path, l2sk_root: Path, ckpt: Path, device: str):
    q._use_repo(dna_root, l2sk_root)
    from model.load_param_data import load_param
    from model.model_DNANet import DNANet, Res_CBAM_block

    try:
        blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(str(ckpt), map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k.replace("module.", ""): v for k, v in state.items()}
    nb_filter, num_blocks = load_param("three", "resnet_18")
    model = DNANet(
        num_classes=1,
        input_channels=3,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=list(nb_filter),
        deep_supervision=True,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"DNA teacher missing keys: {missing[:8]}")
    if unexpected:
        print(f"[warn] DNA teacher unexpected keys: {len(unexpected)}")
    return model.to(device).eval()


def row_of(dataset, model, summary, ckpt, source):
    return {
        "source": source,
        "dataset": dataset,
        "model": model,
        "n_images": int(summary["n_images"]),
        "IoU": summary["IoU"],
        "nIoU": summary["nIoU"],
        "Pd": summary["Pd"],
        "Fa": summary["Fa"],
        "Fa_1e6": summary["Fa_1e6"],
        "iou_std": summary["iou_std"],
        "ckpt": str(ckpt),
    }


def write(rows, out_dir: Path, stamp: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"nuaa_zeroshot_256_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    latest = out_dir / "nuaa_zeroshot_256_latest.csv"
    latest.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "nuaa_zeroshot_256_latest.json").write_text(
        json.dumps({"created": stamp, "size": 256, "thr": 0.5, "match_dist": 3.0, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"[save] {latest}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dna-root", default=str(ROOT / "DNANet"))
    ap.add_argument("--l2sk-root", default=str(ROOT / "Lightweight model comparison" / "L2SKNet"))
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "nuaa_zeroshot_256"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-teacher", action="store_true")
    args = ap.parse_args()

    dna_root = Path(args.dna_root)
    l2sk_root = Path(args.l2sk_root)
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    teacher_ckpt = dna_root / TEACHER_CKPT
    student_ckpt = dna_root / STUDENT_CKPT
    l2_ckpt = l2sk_root / L2SK_CKPT
    for p in (teacher_ckpt, student_ckpt, l2_ckpt):
        if not p.is_file():
            raise SystemExit(f"missing {p}")

    rows = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"device={args.device}", flush=True)
    q._use_repo(l2sk_root, dna_root)
    net = l2sk.load_l2sk(l2sk_root, l2_ckpt, args.device)
    for ds_l2sk, ds_rda in DATASETS:
        images, masks, ids = q.dataset_files(ds_l2sk, ds_rda, l2sk_root, data_root)
        if args.limit:
            ids = ids[: args.limit]
        print(f"\n=== L2SK NUAA -> {ds_l2sk} n={len(ids)} ===", flush=True)
        summary = q.eval_model("l2sk", net, ids, images, masks, args.device, 0.5, 3.0)
        rows.append(row_of(ds_l2sk, "L2SKNet_UNet", summary, l2_ckpt, "NUAA-SIRST"))
        print(
            f"  IoU={summary['IoU']:.4f} nIoU={summary['nIoU']:.4f} "
            f"Pd={summary['Pd']:.4f} Fa={summary['Fa_1e6']:.2f}e-6",
            flush=True,
        )
        write(rows, out_dir, "partial")
    del net

    student = q.load_dna_student(dna_root, l2sk_root, student_ckpt, args.device)
    for ds_l2sk, ds_rda in DATASETS:
        images, masks, ids = q.dataset_files(ds_l2sk, ds_rda, l2sk_root, data_root)
        if args.limit:
            ids = ids[: args.limit]
        print(f"\n=== DNA student NUAA -> {ds_l2sk} n={len(ids)} ===", flush=True)
        summary = q.eval_model("dna", student, ids, images, masks, args.device, 0.5, 3.0)
        rows.append(row_of(ds_l2sk, "DNA-student", summary, student_ckpt, "NUAA-SIRST"))
        print(
            f"  IoU={summary['IoU']:.4f} nIoU={summary['nIoU']:.4f} "
            f"Pd={summary['Pd']:.4f} Fa={summary['Fa_1e6']:.2f}e-6",
            flush=True,
        )
        write(rows, out_dir, "partial")
    del student

    if not args.skip_teacher:
        teacher = load_dna_teacher(dna_root, l2sk_root, teacher_ckpt, args.device)
        for ds_l2sk, ds_rda in DATASETS:
            images, masks, ids = q.dataset_files(ds_l2sk, ds_rda, l2sk_root, data_root)
            if args.limit:
                ids = ids[: args.limit]
            print(f"\n=== DNA teacher NUAA -> {ds_l2sk} n={len(ids)} ===", flush=True)
            summary = q.eval_model("dna", teacher, ids, images, masks, args.device, 0.5, 3.0)
            rows.append(row_of(ds_l2sk, "DNA-teacher", summary, teacher_ckpt, "NUAA-SIRST"))
            print(
                f"  IoU={summary['IoU']:.4f} nIoU={summary['nIoU']:.4f} "
                f"Pd={summary['Pd']:.4f} Fa={summary['Fa_1e6']:.2f}e-6",
                flush=True,
            )
            write(rows, out_dir, "partial")
        del teacher

    write(rows, out_dir, stamp)
    print(f"[save] {out_dir / f'nuaa_zeroshot_256_{stamp}.csv'}", flush=True)


if __name__ == "__main__":
    main()
