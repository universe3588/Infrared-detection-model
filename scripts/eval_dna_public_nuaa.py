#!/usr/bin/env python3
"""用本文教师同一套 256 口径复测公开 DNA-Net NUAA 权重。

主结果：公开权重和本文教师都在本文 NUAA 测试集（86 张）上评估。
对照：公开权重再在 DNA-Net 官方 50_50 测试集（214 张）上评估，
用来核对公开权重能否回到检查点里记录的 mean_IOU。

用法：
  python scripts/eval_dna_public_nuaa.py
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
import eval_l2sk_unified as l2sk  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def read_ids(path: Path) -> list[str]:
    return [Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_teacher(dna_root: Path, ckpt: Path, device: torch.device):
    sys.path.insert(0, str(dna_root))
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
        raise RuntimeError(f"missing keys: {missing[:8]}")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)}")
    recorded = blob.get("mean_IOU") if isinstance(blob, dict) else None
    return model.to(device).eval(), recorded


def evaluate(model, ids, images: Path, masks: Path, device: torch.device):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    metric = l2sk.UnifiedPDFA(3.0)
    for stem in ids:
        img_path = images / f"{stem}.png"
        mask_path = masks / f"{stem}.png"
        if not mask_path.is_file():
            mask_path = masks / f"{stem}_pixels0.png"
        img = Image.open(img_path).convert("RGB").resize((256, 256), Image.BILINEAR)
        mask = Image.open(mask_path).convert("L").resize((256, 256), Image.NEAREST)
        x = tf(img)[None].to(device)
        gt = (np.asarray(mask) > 127).astype(np.uint8)
        with torch.no_grad():
            pred = model(x)
            if isinstance(pred, (list, tuple)):
                pred = pred[-1]
            prob = torch.sigmoid(pred)[0, 0].float().cpu().numpy()
        metric.update((prob > 0.5).astype(np.uint8), gt)
    return metric.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dna-root", default=str(ROOT / "DNANet"))
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST"))
    ap.add_argument("--public-ckpt", default=str(ROOT / "DNANet" / "result" / "public_nuaa" / "DNANet_resnet18_nuaa.pth.tar"))
    ap.add_argument(
        "--teacher-ckpt",
        default=str(ROOT / "DNANet" / "result" / "NUAA-SIRST_DNANet_14_10_2026_11_07_43_wDS" / "mIoU__DNANet_NUAA-SIRST_epoch.pth.tar"),
    )
    ap.add_argument("--official-test", default=str(ROOT / "DNANet" / "dataset" / "NUAA-SIRST" / "50_50" / "test.txt"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "dna_public_nuaa"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_root = Path(args.data_root)
    images, masks = data_root / "images", data_root / "masks"
    paper_ids = read_ids(data_root / "test.txt")
    official_ids = read_ids(Path(args.official_test))

    jobs = [
        ("paper_teacher", Path(args.teacher_ckpt), "paper_test_86", paper_ids),
        ("public_resnet18", Path(args.public_ckpt), "paper_test_86", paper_ids),
        ("public_resnet18", Path(args.public_ckpt), "official_5050_test_214", official_ids),
    ]
    rows = []
    loaded = {}
    for name, ckpt, split, ids in jobs:
        if not ckpt.is_file():
            raise SystemExit(f"missing {ckpt}")
        if name not in loaded:
            print(f"load {name} <- {ckpt}", flush=True)
            loaded[name] = load_teacher(Path(args.dna_root), ckpt, device)
        model, recorded = loaded[name]
        print(f"=== {name} / {split} n={len(ids)} ===", flush=True)
        summary = evaluate(model, ids, images, masks, device)
        row = {
            "model": name,
            "split": split,
            "n_images": int(summary["n_images"]),
            "IoU": summary["IoU"],
            "nIoU": summary["nIoU"],
            "Pd": summary["Pd"],
            "Fa_1e6": summary["Fa_1e6"],
            "ckpt_mean_IOU": recorded if recorded is not None else "",
            "ckpt": str(ckpt),
        }
        rows.append(row)
        print(
            f"  IoU={row['IoU']:.4f} nIoU={row['nIoU']:.4f} Pd={row['Pd']:.4f} Fa={row['Fa_1e6']:.2f}e-6",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"dna_public_nuaa_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    latest = out_dir / "dna_public_nuaa_latest.csv"
    latest.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "dna_public_nuaa_latest.json").write_text(
        json.dumps({"created": stamp, "rows": rows}, indent=2), encoding="utf-8"
    )
    print(f"[save] {latest}")


if __name__ == "__main__":
    main()
