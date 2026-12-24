#!/usr/bin/env python3
"""
复核 L2SKNet 在 NUAA-SIRST / SIRST-V2 上的已有结果。

只检查，不重训：
  1. 划分是否与 DNA-Net 主实验使用的 RDANet trainval/test 完全一致
  2. 训练输入尺寸、测试输入尺寸是否与官方 L2SK 代码一致
  3. 400 epoch 训练曲线是否已经收敛，还是中途掉下去
  4. 若权重还在，用与主表相同的统一脚本复测 IoU / Pd / Fa

用法（项目根目录）：
  python scripts/check_l2sk_hardset.py
  python scripts/check_l2sk_hardset.py --reeval --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L2SK = ROOT / "Lightweight model comparison" / "L2SKNet"
RDA = ROOT / "RDANet-main" / "datasets"
HARD = ("NUAA-SIRST", "SIRST-V2")
CONTROL = ("NUDT-SIRST", "IRSTD-1K")


def stems(path: Path) -> list[str]:
    return [Path(x.strip()).stem for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    mious = [float(x) for x in re.findall(r"pixAcc [0-9.]+, mIoU: ([0-9.]+)", text)]
    losses = [float(x) for x in re.findall(r"total_loss---([0-9.]+)", text)]
    pds = [float(x) for x in re.findall(r"^Pd: ([0-9.]+)", text, re.M)]
    if len(mious) < 400:
        return {"log": str(path), "epochs": len(mious), "complete": False}
    best_i = max(range(len(mious)), key=lambda i: mious[i])
    last50 = mious[-50:]
    return {
        "log": str(path),
        "epochs": len(mious),
        "complete": True,
        "best_miou": mious[best_i],
        "best_epoch": best_i + 1,
        "best_pd": pds[best_i] if best_i < len(pds) else None,
        "last_miou": mious[-1],
        "last50_mean": sum(last50) / len(last50),
        "last50_max": max(last50),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "epochs_within_0.02_of_best": sum(1 for v in mious if v >= mious[best_i] - 0.02),
        "curve": mious,
    }


def latest_log(dataset: str) -> Path | None:
    logs = sorted((L2SK / "log").glob(f"{dataset}_L2SKNet_UNet_*.txt"))
    # 取 epoch 数最多的一份，避免冒烟日志盖住正式 400 epoch
    best = None
    best_n = -1
    for p in logs:
        n = len(re.findall(r"pixAcc [0-9.]+, mIoU:", p.read_text(encoding="utf-8", errors="replace")))
        if n > best_n:
            best, best_n = p, n
    return best


def image_sizes(dataset_dir: Path, ids: list[str]) -> dict:
    from PIL import Image

    sizes = []
    missing = []
    for stem in ids:
        hit = None
        for ext in (".png", ".jpg", ".bmp"):
            p = dataset_dir / "images" / f"{stem}{ext}"
            if p.is_file():
                hit = p
                break
        if hit is None:
            missing.append(stem)
            continue
        with Image.open(hit) as im:
            sizes.append(im.size)
    ws = [w for w, _ in sizes]
    hs = [h for _, h in sizes]
    return {
        "n": len(sizes),
        "missing": missing[:8],
        "n_missing": len(missing),
        "unique_sizes": len(set(sizes)),
        "w_min": min(ws) if ws else None,
        "w_max": max(ws) if ws else None,
        "h_min": min(hs) if hs else None,
        "h_max": max(hs) if hs else None,
    }


def check_split(name: str) -> dict:
    rda_name = "IRSTD-1k" if name == "IRSTD-1K" else name
    rda = RDA / rda_name
    train_rda = stems(rda / "trainval.txt")
    test_rda = stems(rda / "test.txt")
    idx = L2SK / "data" / name / "img_idx"
    train_l2 = stems(idx / f"train_{name}.txt")
    test_l2 = stems(idx / f"test_{name}.txt")
    return {
        "dataset": name,
        "rda_train": len(train_rda),
        "rda_test": len(test_rda),
        "l2sk_train": len(train_l2),
        "l2sk_test": len(test_l2),
        "train_ids_equal": train_rda == train_l2,
        "test_ids_equal": test_rda == test_l2,
        "train_test_overlap": len(set(train_rda) & set(test_rda)),
        "test_sizes": image_sizes(rda, test_rda),
    }


def plot_curves(curves: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=False)
    for ax, name in zip(axes, HARD):
        ys = curves.get(name)
        if not ys:
            ax.set_title(f"{name}: no log")
            continue
        xs = list(range(1, len(ys) + 1))
        ax.plot(xs, ys, color="#1f4e79", lw=1.2)
        bi = max(range(len(ys)), key=lambda i: ys[i])
        ax.scatter([bi + 1], [ys[bi]], color="#b03a2e", s=18, zorder=3)
        ax.axhline(0.75, color="#888888", ls="--", lw=0.8)
        ax.set_title(f"{name}  best={ys[bi]:.3f} @ {bi + 1}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Test mIoU")
        ax.set_xlim(1, len(ys))
        ax.set_ylim(0, 1.0)
        ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def reeval(device: str) -> list[dict]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_l2sk_unified as ev

    rows = []
    for ds_l2sk, ds_rda in ev.DATASETS:
        if ds_l2sk not in HARD:
            continue
        ckpt = L2SK / "log" / ds_l2sk / "L2SKNet_UNet" / "best_miou.pth.tar"
        if not ckpt.is_file():
            rows.append({"dataset": ds_l2sk, "status": f"missing ckpt: {ckpt}"})
            continue
        net = ev.load_l2sk(L2SK, ckpt, device)
        summary = ev.eval_one(net, ds_l2sk, ds_rda, L2SK, RDA, device, 0.5)
        rows.append({"dataset": ds_l2sk, "ckpt": str(ckpt), **summary})
        del net
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/ex04_baselines/l2sk_hardset_check")
    ap.add_argument("--reeval", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    report = {
        "protocol": {
            "model": "L2SKNet_UNet",
            "train_input": "resize to 256x256, grayscale / 255, same as official NUDT/SIRST-aug loader",
            "test_input": "original resolution, pad H/W to multiple of 32, crop back; threshold 0.5",
            "dna_test_input": "DNA-Net test loader resizes to 256x256; L2SK official test keeps original size",
            "split": "RDANet trainval.txt / test.txt, same files used by the DNA-Net student",
            "optimizer": "Adam lr=5e-4, MultiStepLR milestones 200/300, gamma=0.1, 400 epochs",
            "public_number_note": "Do not treat a later paper's NUAA IoU near 0.75 as the target of this protocol.",
        },
        "splits": [],
        "curves": {},
        "controls": {},
        "reeval": [],
    }

    print("==== split ====")
    for name in HARD:
        info = check_split(name)
        report["splits"].append(info)
        ok = info["train_ids_equal"] and info["test_ids_equal"] and info["train_test_overlap"] == 0
        print(
            f"{name}: train {info['l2sk_train']}/{info['rda_train']}  "
            f"test {info['l2sk_test']}/{info['rda_test']}  "
            f"ids_equal={ok}  overlap={info['train_test_overlap']}"
        )
        sz = info["test_sizes"]
        print(
            f"  test original size: n={sz['n']} unique={sz['unique_sizes']}  "
            f"W {sz['w_min']}-{sz['w_max']}  H {sz['h_min']}-{sz['h_max']}  missing={sz['n_missing']}"
        )

    print("==== curves ====")
    curve_map = {}
    for name in HARD + CONTROL:
        log = latest_log(name)
        if log is None:
            print(f"{name}: log missing")
            continue
        parsed = parse_log(log)
        slim = {k: v for k, v in parsed.items() if k != "curve"}
        if name in HARD:
            report["curves"][name] = slim
            if parsed.get("curve"):
                curve_map[name] = parsed["curve"]
        else:
            report["controls"][name] = slim
        if not parsed.get("complete"):
            print(f"{name}: incomplete log {log.name} epochs={parsed['epochs']}")
            continue
        print(
            f"{name}: best {parsed['best_miou']:.4f} @ {parsed['best_epoch']}  "
            f"last {parsed['last_miou']:.4f}  last50_max {parsed['last50_max']:.4f}  "
            f"loss {parsed['loss_first']:.4f}->{parsed['loss_last']:.4f}"
        )

    fig_path = out / "l2sk_hardset_curves.png"
    plot_curves(curve_map, fig_path)
    print(f"[save] {fig_path}")

    if args.reeval:
        print("==== reeval ====")
        report["reeval"] = reeval(args.device)
        for row in report["reeval"]:
            if "IoU" in row:
                print(
                    f"{row['dataset']}: IoU={row['IoU']:.4f}  Pd={row['Pd']:.4f}  "
                    f"Fa={row['Fa_1e6']:.2f}e-6  n={int(row['n_images'])}"
                )
            else:
                print(row)

    # 判定：划分一致、曲线已跑满 400、后 50 epoch 没有回到峰值附近，则当前数字应保留
    verdict = []
    for info in report["splits"]:
        if not (info["train_ids_equal"] and info["test_ids_equal"] and info["train_test_overlap"] == 0):
            verdict.append(f"{info['dataset']}: split mismatch, do not keep the current number yet")
    for name, cur in report["curves"].items():
        if not cur.get("complete"):
            verdict.append(f"{name}: training log incomplete")
            continue
        if cur["last50_max"] + 0.03 < cur["best_miou"]:
            verdict.append(
                f"{name}: best {cur['best_miou']:.4f} at epoch {cur['best_epoch']}, "
                f"last-50 max {cur['last50_max']:.4f}; curve did not climb toward 0.75"
            )
        else:
            verdict.append(f"{name}: late epochs stayed near the best value")
    report["verdict"] = verdict
    print("==== verdict ====")
    for line in verdict:
        print(line)

    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "NUAA-SIRST", "SIRST-V2"])
        nuaa = curve_map.get("NUAA-SIRST", [])
        sirst = curve_map.get("SIRST-V2", [])
        for i in range(max(len(nuaa), len(sirst))):
            w.writerow([
                i + 1,
                f"{nuaa[i]:.6f}" if i < len(nuaa) else "",
                f"{sirst[i]:.6f}" if i < len(sirst) else "",
            ])
    print(f"[save] {out / 'report.json'}")


if __name__ == "__main__":
    main()
