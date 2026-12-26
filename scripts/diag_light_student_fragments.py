#!/usr/bin/env python3
"""Check whether the light student's split targets are holes below threshold 0.5."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_l2sk_dna_256_quality as dna  # noqa: E402


def analyze(model, stem, img_dir, mask_dir, device):
    prob = dna.infer_dna(model, dna.dna_input(img_dir / f"{stem}.png"), device)
    gt = dna.dna_gt(mask_dir / f"{stem}.png")
    pred = (prob > 0.5).astype(np.uint8)
    gt_pix = gt > 0
    print(stem, "gt", int(gt_pix.sum()), "pred", int(pred.sum()), "hit", int((pred & gt).sum()))
    print("  gt prob mean/min", float(prob[gt_pix].mean()), float(prob[gt_pix].min()))
    for thr in (0.3, 0.4, 0.5):
        p = prob > thr
        lab = measure.label(p, connectivity=2)
        print(
            f"  thr {thr}: pred {int(p.sum())} blobs {int(lab.max())} "
            f"gt_covered {int((p & gt_pix).sum())}/{int(gt_pix.sum())}"
        )
    mid = gt_pix & (prob >= 0.2) & (prob <= 0.5)
    low = gt_pix & (prob < 0.2)
    print(
        "  gt pix prob<0.2", int(low.sum()),
        "0.2-0.5", int(mid.sum()),
        ">0.5", int((gt_pix & (prob > 0.5)).sum()),
    )


def main():
    device = "cuda"
    ckpt = (
        ROOT / "DNANet" / "compress_runs" / "strong_teacher_nuaa_light_kd05"
        / "NUAA-SIRST_pipeline_20261226_114225" / "student_best.pth.tar"
    )
    model = dna.load_dna_student(
        ROOT / "DNANet",
        ROOT / "Lightweight model comparison" / "L2SKNet",
        ckpt,
        device,
    )
    img_dir = ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST" / "images"
    mask_dir = ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST" / "masks"
    for stem in ("Misc_60", "Misc_137"):
        analyze(model, stem, img_dir, mask_dir, device)


if __name__ == "__main__":
    main()
