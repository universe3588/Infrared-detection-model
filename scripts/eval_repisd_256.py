#!/usr/bin/env python3
"""用统一 256 口径测试重训后的 RepISD-Net deploy 权重。

口径与 scripts/eval_pd_fa_unified.py 一致：
  输入缩放到 256，RepISD 测试均值方差，前景通道阈值 0.5，
  连通域质心距离 < 3，报告 IoU / nIoU / Pd / Fa。

用法：
  python scripts/eval_repisd_256.py --datasets NUAA-SIRST,SIRST-V2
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
REP_ROOT = ROOT / "Lightweight model comparison" / "RepISD-Net"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(REP_ROOT))

import eval_l2sk_unified as l2sk  # noqa: E402
from convert_tool.convert_CDC import config_model  # noqa: E402
from model.RepISD import RepISD  # noqa: E402
from train_repisd_same_protocol import TEST_MEAN, TEST_STD, resolve_image, resolve_mask, split_files, read_ids  # noqa: E402

DATA_NAME = {
    "NUAA-SIRST": "NUAA-SIRST",
    "SIRST-V2": "SIRST-V2",
    "NUDT-SIRST": "NUDT-SIRST",
    "IRSTD-1K": "IRSTD-1k",
    "IRSTD-1k": "IRSTD-1k",
}


def load_deploy(ckpt: Path, device: torch.device):
    cdc = config_model("cdc")
    model = RepISD(cdc[0], bins=(1, 2, 3, 6), dropout=0.1, classes=2, convert=True, deploy=True)
    try:
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(str(ckpt), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets"))
    ap.add_argument("--ckpt-root", default=str(ROOT / "results" / "ex04_baselines" / "repisd_retrain"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "repisd_retrain"))
    ap.add_argument("--datasets", default="NUAA-SIRST,SIRST-V2")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device(args.device)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(TEST_MEAN, TEST_STD)])
    rows = []
    for name in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        dataset = DATA_NAME.get(name, name)
        ckpt = Path(args.ckpt_root) / name / "deploy.pth.tar"
        if not ckpt.is_file():
            ckpt = Path(args.ckpt_root) / dataset / "deploy.pth.tar"
        if not ckpt.is_file():
            raise SystemExit(f"missing deploy weight: {ckpt}")
        _, test_txt = split_files(Path(args.data_root), dataset)
        ids = read_ids(test_txt)
        images = Path(args.data_root) / dataset / "images"
        masks = Path(args.data_root) / dataset / "masks"
        model = load_deploy(ckpt, device)
        metric = l2sk.UnifiedPDFA(3.0)
        print(f"\n=== {name} <- {ckpt} n={len(ids)} ===", flush=True)
        for stem in ids:
            img = Image.open(resolve_image(images, stem)).convert("RGB").resize((256, 256), Image.BILINEAR)
            mask = Image.open(resolve_mask(masks, stem)).convert("L").resize((256, 256), Image.NEAREST)
            x = tf(img)[None].to(device)
            gt = (np.asarray(mask) > 127).astype(np.uint8)
            with torch.no_grad():
                pred = model(x)[:, 1:, :, :][0, 0].float().cpu().numpy()
            metric.update((pred > args.thr).astype(np.uint8), gt)
        summary = metric.summary()
        row = {
            "dataset": name,
            "model": "RepISD-Net-retrain",
            "n_images": int(summary["n_images"]),
            "IoU": summary["IoU"],
            "nIoU": summary["nIoU"],
            "Pd": summary["Pd"],
            "Fa": summary["Fa"],
            "Fa_1e6": summary["Fa_1e6"],
            "ckpt": str(ckpt),
        }
        rows.append(row)
        print(
            f"  IoU={row['IoU']:.4f} nIoU={row['nIoU']:.4f} Pd={row['Pd']:.4f} Fa={row['Fa_1e6']:.2f}e-6",
            flush=True,
        )
        del model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"repisd_retrain_256_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    latest = out_dir / "repisd_retrain_256_latest.csv"
    latest.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "repisd_retrain_256_latest.json").write_text(
        json.dumps({"created": stamp, "rows": rows}, indent=2), encoding="utf-8"
    )
    print(f"[save] {latest}")


if __name__ == "__main__":
    main()
