#!/usr/bin/env python3
"""按同一 256 协议从零重训 RepISD-Net。

协议：
  - 从零训练，不加载公开权重
  - NUAA-SIRST 使用与 RepISD / 本项目相同的 trainval/test 划分
  - SIRST-V2 使用本项目 trainval/test 划分（RepISD 官方未提供该集）
  - 优化器沿用 RepISD 官方：Adagrad、lr=0.05
  - 有目标的图使用官方 Dice
  - 空掩膜图使用前景质量惩罚。SIRST-V2 约一半训练图没有目标，官方 Dice 在这些图上梯度为 0，网络不会抑制虚警
  - NUAA-SIRST 仍用官方 256 crop。该集没有空掩膜，损失退化为官方 Dice
  - SIRST-V2 整图缩放到 256，避免随机 crop 裁掉小目标
  - 测试尺寸固定 256。最终数字用 scripts/eval_repisd_256.py 按统一口径重测

用法（建议在有 CUDA 的机器上）：
  python scripts/train_repisd_same_protocol.py --datasets SIRST-V2 --aug resize --out-dir results/ex04_baselines/repisd_retrain_resize
  python scripts/eval_repisd_256.py --datasets SIRST-V2 --ckpt-root results/ex04_baselines/repisd_retrain_resize --out-dir results/ex04_baselines/repisd_retrain_resize
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as Data
from PIL import Image, ImageFilter, ImageOps
from torch.optim import lr_scheduler
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
REP_ROOT = ROOT / "Lightweight model comparison" / "RepISD-Net"
sys.path.insert(0, str(REP_ROOT))

from convert_tool.convert_CDC import config_model, convert_CDC  # noqa: E402
from model.ECB import ECB_deploy  # noqa: E402
from model.RepISD import RepISD  # noqa: E402
from utils.dice_loss import dice_loss  # noqa: E402
from utils.utils import weights_init_xavier  # noqa: E402

TRAIN_MEAN = [0.3546, 0.3544, 0.3553]
TRAIN_STD = [0.2634, 0.2632, 0.2639]
TEST_MEAN = [0.4287, 0.4290, 0.4314]
TEST_STD = [0.2277, 0.2276, 0.2292]


def read_ids(path: Path) -> list[str]:
    return [Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_files(data_root: Path, dataset: str) -> tuple[Path, Path]:
    ds = data_root / dataset
    train_txt = ds / "trainval.txt"
    test_txt = ds / "test.txt"
    if train_txt.is_file() and test_txt.is_file():
        return train_txt, test_txt
    nested = ds / "idx_427"
    train_txt = nested / "trainval.txt"
    test_txt = nested / "test.txt"
    if train_txt.is_file() and test_txt.is_file():
        return train_txt, test_txt
    raise FileNotFoundError(f"找不到 {dataset} 的 trainval/test 划分: {ds}")


def resolve_image(images: Path, stem: str) -> Path:
    for ext in (".png", ".jpg", ".bmp"):
        path = images / f"{stem}{ext}"
        if path.is_file():
            return path
    raise FileNotFoundError(images / stem)


def resolve_mask(masks: Path, stem: str) -> Path:
    for name in (f"{stem}.png", f"{stem}_pixels0.png", f"{stem}_mask.png"):
        path = masks / name
        if path.is_file():
            return path
    raise FileNotFoundError(masks / stem)


def resolve_aug(dataset: str, aug: str) -> str:
    if aug != "auto":
        return aug
    return "resize" if dataset == "SIRST-V2" else "crop"


class RepISDSplitDataset(Data.Dataset):
    def __init__(self, data_root: Path, dataset: str, mode: str, base_size: int, limit: int = 0, aug: str = "crop"):
        train_txt, test_txt = split_files(data_root, dataset)
        ids = read_ids(train_txt if mode == "train" else test_txt)
        if limit > 0:
            ids = ids[:limit]
        self.ids = ids
        self.images = data_root / dataset / "images"
        self.masks = data_root / dataset / "masks"
        self.mode = mode
        self.aug = aug
        self.base_size = base_size
        self.crop_size = base_size
        mean, std = (TRAIN_MEAN, TRAIN_STD) if mode == "train" else (TEST_MEAN, TEST_STD)
        self.img_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        stem = self.ids[index]
        img = Image.open(resolve_image(self.images, stem)).convert("RGB")
        mask = Image.open(resolve_mask(self.masks, stem)).convert("L")
        if self.mode == "train" and self.aug == "crop":
            img, mask = self._train_transform(img, mask)
        elif self.mode == "train" and self.aug == "resize":
            img, mask = self._resize_transform(img, mask)
        else:
            img = img.resize((self.base_size, self.base_size), Image.BILINEAR)
            mask = mask.resize((self.base_size, self.base_size), Image.NEAREST)
        img = self.img_tf(img)
        mask = transforms.ToTensor()(mask)
        mask = (mask > 0.5).float()
        return img, mask

    def _resize_transform(self, img, mask):
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        img = img.resize((self.base_size, self.base_size), Image.BILINEAR)
        mask = mask.resize((self.base_size, self.base_size), Image.NEAREST)
        return img, mask

    def _train_transform(self, img, mask):
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        long_size = random.randint(int(self.base_size * 0.5), int(self.base_size * 2.0))
        w, h = img.size
        if h > w:
            oh = long_size
            ow = int(1.0 * w * long_size / h + 0.5)
            short_size = ow
        else:
            ow = long_size
            oh = int(1.0 * h * long_size / w + 0.5)
            short_size = oh
        img = img.resize((ow, oh), Image.BILINEAR)
        mask = mask.resize((ow, oh), Image.NEAREST)
        if short_size < self.crop_size:
            padh = self.crop_size - oh if oh < self.crop_size else 0
            padw = self.crop_size - ow if ow < self.crop_size else 0
            img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
            mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=0)
        w, h = img.size
        x1 = random.randint(0, w - self.crop_size)
        y1 = random.randint(0, h - self.crop_size)
        img = img.crop((x1, y1, x1 + self.crop_size, y1 + self.crop_size))
        mask = mask.crop((x1, y1, x1 + self.crop_size, y1 + self.crop_size))
        if random.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.random()))
        return img, mask


def build_model(device: torch.device, convert: bool, deploy: bool) -> RepISD:
    cdc = config_model("cdc")
    model = RepISD(cdc[0], bins=(1, 2, 3, 6), dropout=0.1, classes=2, convert=convert, deploy=deploy)
    return model.to(device)


def iou_of(pred: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    pred_bin = pred > 0.5
    mask_bin = mask > 0.5
    inter = torch.logical_and(pred_bin, mask_bin).sum().item()
    union = torch.logical_or(pred_bin, mask_bin).sum().item()
    return float(inter), float(union)


def batch_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """有目标的图用官方 Dice；空掩膜图惩罚预测出的前景质量。"""
    losses = []
    flat_mask = mask.flatten(1)
    for index in range(pred.shape[0]):
        one_pred = pred[index:index + 1]
        one_mask = mask[index:index + 1]
        if float(flat_mask[index].sum()) > 0:
            losses.append(dice_loss(one_pred, one_mask))
        else:
            # 预测接近全 1 时，前景质量比的梯度会消失；用平均前景概率才能压住空图虚警。
            losses.append(one_pred.mean())
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    inter = union = pos_inter = pos_union = 0.0
    empty_pred = empty_pixels = 0.0
    for img, mask in loader:
        img = img.to(device)
        mask = mask.to(device)
        pred = model(img)[:, 1:, :, :]
        i, u = iou_of(pred, mask)
        inter += i
        union += u
        target_count = mask.flatten(1).sum(1)
        for index in range(pred.shape[0]):
            if float(target_count[index]) > 0:
                pi, pu = iou_of(pred[index:index + 1], mask[index:index + 1])
                pos_inter += pi
                pos_union += pu
            else:
                empty_pred += float((pred[index] > 0.5).sum())
                empty_pixels += float(pred[index].numel())
    return {
        "val_iou": inter / union if union > 0 else 0.0,
        "val_iou_pos": pos_inter / pos_union if pos_union > 0 else 0.0,
        "empty_fp": empty_pred / empty_pixels if empty_pixels > 0 else 0.0,
    }


def export_deploy(train_state: dict, out_path: Path, device: torch.device) -> None:
    converted = convert_CDC(train_state, "cdc")
    model = build_model(device, convert=True, deploy=False)
    model.load_state_dict(converted, strict=True)
    deploy = ECB_deploy(model, save_path=None, do_copy=True)
    torch.save(deploy.state_dict(), out_path)


def train_one(args, dataset: str, device: torch.device) -> Path:
    out_dir = Path(args.out_dir) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    aug = resolve_aug(dataset, args.aug)
    train_set = RepISDSplitDataset(Path(args.data_root), dataset, "train", args.base_size, args.limit, aug=aug)
    val_set = RepISDSplitDataset(Path(args.data_root), dataset, "val", args.base_size, args.limit, aug=aug)
    train_loader = Data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=False
    )
    val_loader = Data.DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, drop_last=False
    )

    model = build_model(device, convert=False, deploy=False)
    model.apply(weights_init_xavier)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    best_iou = -1.0
    best_path = out_dir / "best_train.pth.tar"
    log_path = out_dir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_iou", "val_iou_pos", "empty_fp"])

    print(f"[{dataset}] train={len(train_set)} val={len(val_set)} aug={aug} device={device}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        losses = []
        bar = tqdm(train_loader, desc=f"{dataset} {epoch+1}/{args.epochs}", leave=False)
        for img, mask in bar:
            img = img.to(device)
            mask = mask.to(device)
            pred = model(img)[:, 1:, :, :]
            loss = batch_loss(pred, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            bar.set_postfix(loss=f"{np.mean(losses):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.5f}")
        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        val_iou = metrics["val_iou"]
        train_loss = float(np.mean(losses)) if losses else 0.0
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch + 1,
                optimizer.param_groups[0]["lr"],
                f"{train_loss:.6f}",
                f"{val_iou:.6f}",
                f"{metrics['val_iou_pos']:.6f}",
                f"{metrics['empty_fp']:.6e}",
            ])
        print(
            f"[{dataset}] epoch {epoch+1}: loss={train_loss:.4f} "
            f"val_iou={val_iou:.4f} pos_iou={metrics['val_iou_pos']:.4f} "
            f"empty_fp={metrics['empty_fp']:.3e}",
            flush=True,
        )
        if epoch + 1 == 20 and val_iou < 0.20:
            print(
                f"[{dataset}] 第 20 轮验证 IoU 仍低于 0.20，这次训练不能作为对照结果。",
                flush=True,
            )
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(
                {"epoch": epoch + 1, "best_iou": best_iou, "state_dict": model.state_dict(), "dataset": dataset},
                best_path,
            )

    blob = torch.load(best_path, map_location="cpu", weights_only=False)
    deploy_path = out_dir / "deploy.pth.tar"
    export_deploy(blob["state_dict"], deploy_path, device)
    meta = {
        "dataset": dataset,
        "best_epoch": blob["epoch"],
        "best_val_iou": blob["best_iou"],
        "train_ckpt": str(best_path),
        "deploy_ckpt": str(deploy_path),
        "aug": aug,
        "protocol": "from scratch, 256, Dice on targets, empty-mask penalty, Adagrad, project split",
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{dataset}] best epoch={blob['epoch']} val_iou={blob['best_iou']:.4f}", flush=True)
    print(f"[{dataset}] deploy -> {deploy_path}", flush=True)
    return deploy_path


def parse_args():
    p = argparse.ArgumentParser(description="Retrain RepISD-Net from scratch under the 256 protocol")
    p.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "ex04_baselines" / "repisd_retrain"))
    p.add_argument("--datasets", default="NUAA-SIRST,SIRST-V2")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--base-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="只用前 N 张，供冒烟")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--aug", choices=["auto", "crop", "resize"], default="auto",
                   help="auto: SIRST-V2 用整图缩放，其余数据集用官方 crop")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("当前环境没有 CUDA，RepISD 重训请放到 GPU 机器上跑")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat(timespec="seconds")
    for dataset in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        train_one(args, dataset, device)
    print(f"[done] started={started}")
    print("下一步：python scripts/eval_repisd_256.py --datasets", args.datasets)


if __name__ == "__main__":
    main()
