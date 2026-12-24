#!/usr/bin/env python3
"""PC 端对照：同一 DNA-Net 学生在两种输入尺度下的 NUAA IoU。

imagenet: 与论文统一评测一致，/255 后再做 ImageNet 归一化。
div255:   只做 /255，对应 RKNN 默认 mean=0, std=255 的板上输入。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
DNA = ROOT / "DNANet"
sys.path.insert(0, str(DNA))

from model.load_param_data import load_param  # noqa: E402
from model.model_DNANet import DNANet, Res_CBAM_block  # noqa: E402


def load_student(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    nb = ckpt.get("nb_filter")
    if not nb:
        raise SystemExit("student ckpt missing nb_filter")
    _, blocks = load_param("three", "resnet_18")
    model = DNANet(1, 3, Res_CBAM_block, list(blocks), list(nb), True)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def score(model, data_dir: Path, ids, mode: str):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    inter = union = 0.0
    hits = targets = 0
    fa_pixels = pixels = 0
    samples = []
    with torch.no_grad():
        for stem in ids:
            img = Image.open(data_dir / "images" / f"{stem}.png").convert("RGB")
            mask = Image.open(data_dir / "masks" / f"{stem}.png").convert("L")
            img = img.resize((256, 256), Image.BILINEAR)
            mask = mask.resize((256, 256), Image.NEAREST)
            x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1) / 255.0
            if mode == "imagenet":
                x = (x - mean) / std
            gt = (np.array(mask) > 127).astype(np.uint8)
            logits = model(x.unsqueeze(0))
            if isinstance(logits, (list, tuple)):
                logits = logits[-1]
            prob = torch.sigmoid(logits)[0, 0].numpy()
            pred = (prob > 0.5).astype(np.uint8)
            inter_i = float((pred & gt).sum())
            union_i = float((pred | gt).sum())
            inter += inter_i
            union += union_i
            samples.append(inter_i / union_i if union_i else 1.0)
            pixels += pred.size
            pred_props = measure.regionprops(measure.label(pred, connectivity=2))
            gt_props = measure.regionprops(measure.label(gt, connectivity=2))
            targets += len(gt_props)
            remaining = list(pred_props)
            for g in gt_props:
                gc = np.array(g.centroid)
                hit = None
                for i, p in enumerate(remaining):
                    if float(np.linalg.norm(np.array(p.centroid) - gc)) < 3.0:
                        hit = i
                        hits += 1
                        break
                if hit is not None:
                    remaining.pop(hit)
            fa_pixels += sum(float(p.area) for p in remaining)
    return {
        "mode": mode,
        "IoU": inter / union if union else 0.0,
        "nIoU": float(np.mean(samples)),
        "Pd": hits / targets if targets else 0.0,
        "Fa_1e6": fa_pixels / pixels * 1e6 if pixels else 0.0,
        "n_images": len(ids),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "DNANet" / "compress_runs" / "NUAA-SIRST_pipeline_20261029_181406" / "student_best.pth.tar"))
    ap.add_argument("--data", default=str(ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST"))
    ap.add_argument("--out", default=str(ROOT / "deploy_rk3588" / "outputs" / "board_eval_nuaa" / "pytorch_ref.json"))
    args = ap.parse_args()
    data = Path(args.data)
    ids = [Path(x.strip()).stem for x in (data / "test.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    model = load_student(Path(args.ckpt))
    rows = [score(model, data, ids, "imagenet"), score(model, data, ids, "div255")]
    for row in rows:
        print(
            f"{row['mode']}: IoU={row['IoU']:.4f}  Pd={row['Pd']:.4f}  "
            f"Fa={row['Fa_1e6']:.2f}e-6  n={row['n_images']}"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("[save]", out)


if __name__ == "__main__":
    main()
