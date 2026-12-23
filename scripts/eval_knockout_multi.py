#!/usr/bin/env python3
"""
多骨干无重训通道敲除（Fig. 8 扩展）。

一个进程只跑一个骨干（各骨干的 model/compress 包同名）。
外层 scripts/run_knockout_multi.sh 负责依次调用。

曲线
  topk_I       : 先去掉 I 最高的通道
  bottomk_I    : 先去掉 I 最低的通道
  bottomk_l1   : 先去掉 ℓ1 权重范数最小的通道（标准 ℓ1 剪枝方向）
  random       : 5 个种子的嵌套随机顺序，输出 mean ± std

共掩码：同一 stage 的所有共掩码输出通道共用同一组删除下标。
评测：全程 model.eval() + torch.no_grad()。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


METHODS = ("topk_I", "bottomk_I", "bottomk_l1")


def parse_args():
    p = argparse.ArgumentParser(description="Multi-backbone no-retrain channel knockout")
    p.add_argument("--backbone", required=True, choices=["dna", "msh", "uiu"])
    p.add_argument("--repo", required=True, help="该骨干仓库目录")
    p.add_argument("--teacher-ckpt", required=True)
    p.add_argument("--scores-path", default="", help="主实验 scores.pt；空则现场计算并保存")
    p.add_argument("--dataset", default="NUAA-SIRST")
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ratios", default="0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5")
    p.add_argument("--random-seeds", default="0,1,2,3,4")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--score-batches", type=int, default=50)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_state(path: str) -> dict:
    ckpt = torch_load(path)
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "net", "teacher", "student"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
        else:
            state = ckpt
        return {k.replace("module.", ""): v for k, v in state.items()}
    raise ValueError(f"cannot parse {path}")


def load_scores(path: str) -> Dict[str, torch.Tensor]:
    payload = torch_load(path)
    scores = payload["scores"] if isinstance(payload, dict) and "scores" in payload else payload
    out = {}
    for k, v in scores.items():
        key = str(k) if str(k).startswith("stage") else f"stage{k}"
        out[key] = v.detach().float().cpu().flatten()
    return out


def snapshot_buffers(model: nn.Module):
    return {n: b.detach().clone() for n, b in model.named_buffers()}


def restore_buffers(model: nn.Module, snap) -> None:
    with torch.no_grad():
        for n, b in model.named_buffers():
            if n in snap:
                b.copy_(snap[n].to(b.device))


def force_eval(model: nn.Module) -> None:
    model.eval()
    for m in model.modules():
        m.training = False
    if model.training:
        raise RuntimeError("model is not in eval mode")


# ---------------------------------------------------------------------------
# 共掩码敲除：每个骨干给出“共掩码输出”的产生位置
# ---------------------------------------------------------------------------
def _zero_tensor(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    t = t.clone()
    t[:, idx.to(t.device)] = 0
    return t


def make_zero_hook(idx: torch.Tensor):
    idx = idx.long().cpu()

    def _hook(_m, _inp, out):
        if torch.is_tensor(out):
            return _zero_tensor(out, idx)
        if isinstance(out, tuple):
            return tuple(_zero_tensor(o, idx) if torch.is_tensor(o) else o for o in out)
        if isinstance(out, list):
            return [_zero_tensor(o, idx) if torch.is_tensor(o) else o for o in out]
        return out

    return _hook


class Backend:
    name = ""
    widths: List[int]

    def comask_targets(self) -> Dict[int, List[nn.Module]]:
        raise NotImplementedError

    def l1_scores(self) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def score(self, alpha, max_batches) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def eval_iou(self, limit: int) -> float:
        raise NotImplementedError


class DNABackend(Backend):
    name = "dna"

    def __init__(self, args, device):
        from torch.utils.data import DataLoader
        from torchvision import transforms
        from model.load_param_data import load_dataset, load_param
        from model.model_DNANet import DNANet, Res_CBAM_block
        from model.utils import TestSetLoader
        from compress.adapters.dnanet_adapter import DNANetAdapter

        nb, blocks = load_param("three", "resnet_18")
        model = DNANet(1, 3, Res_CBAM_block, list(blocks), list(nb), True)
        missing, _ = model.load_state_dict(load_state(args.teacher_ckpt), strict=False)
        if missing:
            raise RuntimeError(f"DNA teacher missing keys: {missing[:5]}")
        self.model = model.to(device)
        force_eval(self.model)
        self.device = device
        self.adapter = DNANetAdapter(list(nb))
        self.widths = list(nb)

        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        train_ids, test_ids, _ = load_dataset(args.data_root, args.dataset, "50_50", 0, 42)
        ds_dir = os.path.join(args.data_root, args.dataset)
        kw = dict(dataset_dir=ds_dir, base_size=256, crop_size=256, transform=tf, suffix=".png")
        self.train_loader = DataLoader(TestSetLoader(img_id=train_ids, **kw), batch_size=4,
                                       shuffle=True, num_workers=args.workers, drop_last=True)
        self.test_loader = DataLoader(TestSetLoader(img_id=test_ids, **kw), batch_size=4,
                                      shuffle=False, num_workers=args.workers)
        self.n_test = len(test_ids)

    def comask_targets(self):
        targets = {s: list(ms) for s, ms in self.adapter.get_hook_modules(self.model).items()}
        # 剪枝时 conv0_*_1x1 的输出也按 stage0 共掩码切片
        for name in ("conv0_1_1x1", "conv0_2_1x1", "conv0_3_1x1", "conv0_4_1x1"):
            m = getattr(self.model, name, None)
            if m is not None:
                targets[0].append(m)
        return targets

    def l1_scores(self):
        from compress.importance import l1_weight_scores
        return l1_weight_scores(self.model, self.adapter, device="cpu")

    def score(self, alpha, max_batches):
        from compress.importance import ImportanceEstimator
        est = ImportanceEstimator(self.adapter, alpha=alpha, dilate=3, max_batches=max_batches)
        return est.estimate(self.model, self.train_loader, device=str(self.device))

    def eval_iou(self, limit):
        from model.metric import mIoU
        from compress.losses import take_final
        force_eval(self.model)
        metric = mIoU(1)
        n = 0
        with torch.no_grad():
            for data, labels in self.test_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                metric.update(take_final(self.model(data)), labels)
                n += data.size(0)
                if limit and n >= limit:
                    break
        _, miou = metric.get()
        return float(miou)


class MSHBackend(Backend):
    name = "msh"

    def __init__(self, args, device):
        from torch.utils.data import DataLoader
        from model.MSHNet import MSHNet
        from utils.data import IRSTD_Dataset
        from compress.adapters.mshnet_adapter import MSHNetAdapter, TEACHER_CHANNELS

        model = MSHNet(3)
        missing, _ = model.load_state_dict(load_state(args.teacher_ckpt), strict=False)
        if missing:
            raise RuntimeError(f"MSH teacher missing keys: {missing[:5]}")
        self.model = model.to(device)
        force_eval(self.model)
        self.device = device
        self.adapter = MSHNetAdapter(TEACHER_CHANNELS)
        self.widths = list(TEACHER_CHANNELS)

        da = SimpleNamespace(dataset_dir=os.path.join(args.data_root, args.dataset),
                             crop_size=256, base_size=256)
        self.train_loader = DataLoader(IRSTD_Dataset(da, mode="train"), 4, shuffle=True,
                                       drop_last=True, num_workers=args.workers)
        val = IRSTD_Dataset(da, mode="val")
        self.test_loader = DataLoader(val, 4, shuffle=False, drop_last=False, num_workers=args.workers)
        self.n_test = len(val)

    def comask_targets(self):
        targets = {s: list(ms) for s, ms in self.adapter.get_hook_modules(self.model).items()}
        # 剪枝时 conv_init 输出按 stage0 共掩码切片
        targets[0].append(self.model.conv_init)
        return targets

    def l1_scores(self):
        scores = {}
        hooks = self.adapter.get_hook_modules(self.model)
        for s, mods in hooks.items():
            acc = torch.zeros(self.widths[s])
            for m in mods:
                acc += m.conv2.weight.detach().abs().mean(dim=(1, 2, 3)).cpu()
            scores[f"stage{s}"] = acc / max(len(mods), 1)
        return scores

    def score(self, alpha, max_batches):
        from compress.importance import ImportanceEstimator
        est = ImportanceEstimator(self.adapter, alpha=alpha, dilate=3, max_batches=max_batches)
        return est.estimate(self.model, self.train_loader, device=self.device)

    def eval_iou(self, limit):
        from utils.metric import mIoU
        force_eval(self.model)
        metric = mIoU(1)
        n = 0
        with torch.no_grad():
            for data, mask in self.test_loader:
                data, mask = data.to(self.device), mask.to(self.device)
                _, pred = self.model(data, True)
                metric.update(pred, mask)
                n += data.size(0)
                if limit and n >= limit:
                    break
        _, miou = metric.get()
        return float(miou)


class UIUBackend(Backend):
    name = "uiu"

    def __init__(self, args, device):
        from model import UIUNET
        from train_irstd import build_loaders
        from compress.adapters.uiunet_adapter import UIUNetAdapter, TEACHER_STAGE_WIDTHS

        model = UIUNET(3, 1)
        missing, _ = model.load_state_dict(load_state(args.teacher_ckpt), strict=False)
        if missing:
            raise RuntimeError(f"UIU teacher missing keys: {missing[:5]}")
        self.model = model.to(device)
        force_eval(self.model)
        self.device = device
        self.adapter = UIUNetAdapter(TEACHER_STAGE_WIDTHS)
        self.widths = list(TEACHER_STAGE_WIDTHS)

        la = SimpleNamespace(rescale=320, crop=288, batch_size=3, workers=args.workers)
        self.train_loader, self.test_loader = build_loaders(
            la, os.path.join(args.data_root, args.dataset))
        self.n_test = len(self.test_loader.dataset)

    def comask_targets(self):
        from compress.adapters.uiunet_adapter import ENC_STAGE_IDS, DEC_STAGE_IDS
        m = self.model
        targets = {s: [] for s in range(4)}
        enc = ["stage1", "stage2", "stage3", "stage4", "stage5", "stage6"]
        dec = ["stage5d", "stage4d", "stage3d", "stage2d", "stage1d"]
        for names, sids in ((enc, ENC_STAGE_IDS), (dec, DEC_STAGE_IDS)):
            for nm, sid in zip(names, sids):
                rsu = getattr(m, nm)
                # 剪枝里 keep_out 作用在 rebnconvin 与 rebnconv1d 的输出
                targets[sid].append(rsu.rebnconvin)
                targets[sid].append(rsu.rebnconv1d)
        for nm, sid in (("fuse5", 3), ("fuse4", 3), ("fuse3", 2), ("fuse2", 1)):
            targets[sid].append(getattr(m, nm))
        return targets

    def l1_scores(self):
        from compress.adapters.uiunet_adapter import ENC_STAGE_IDS, DEC_STAGE_IDS
        m = self.model
        convs = {s: [] for s in range(4)}
        enc = ["stage1", "stage2", "stage3", "stage4", "stage5", "stage6"]
        dec = ["stage5d", "stage4d", "stage3d", "stage2d", "stage1d"]
        for names, sids in ((enc, ENC_STAGE_IDS), (dec, DEC_STAGE_IDS)):
            for nm, sid in zip(names, sids):
                rsu = getattr(m, nm)
                convs[sid] += [rsu.rebnconvin.conv_s1, rsu.rebnconv1d.conv_s1]
        for nm, sid in (("fuse5", 3), ("fuse4", 3), ("fuse3", 2), ("fuse2", 1)):
            f = getattr(m, nm)
            convs[sid] += [f.feature_high[0], f.post[0]]
        scores = {}
        for s, cs in convs.items():
            acc = torch.zeros(self.widths[s])
            for c in cs:
                acc += c.weight.detach().abs().mean(dim=(1, 2, 3)).cpu()
            scores[f"stage{s}"] = acc / max(len(cs), 1)
        return scores

    def score(self, alpha, max_batches):
        from compress.importance import ImportanceEstimator
        est = ImportanceEstimator(self.adapter, alpha=alpha, dilate=3, max_batches=max_batches)
        return est.estimate(self.model, self.train_loader, device=self.device)

    def eval_iou(self, limit):
        from train_irstd import soft_iou
        force_eval(self.model)
        ious = []
        n = 0
        with torch.no_grad():
            for batch in self.test_loader:
                x = batch["image"].float().to(self.device)
                y = batch["label"].float().to(self.device)
                d0 = self.model(x)[0]
                ious.append(soft_iou(d0, y))
                n += x.size(0)
                if limit and n >= limit:
                    break
        return float(np.mean(ious)) if ious else 0.0


BACKENDS = {"dna": DNABackend, "msh": MSHBackend, "uiu": UIUBackend}


def attach(backend: Backend, drop: Dict[int, torch.Tensor]):
    handles = []
    targets = backend.comask_targets()
    for s, mods in targets.items():
        idx = drop.get(s)
        if idx is None or idx.numel() == 0:
            continue
        fn = make_zero_hook(idx)
        for mod in mods:
            handles.append(mod.register_forward_hook(fn))
    return handles


def clear(handles) -> None:
    for h in handles:
        h.remove()
    handles.clear()


def check_comask(backend: Backend) -> None:
    """确认每个共掩码产生位置的输出宽度等于该 stage 宽度。"""
    targets = backend.comask_targets()
    for s in range(len(backend.widths)):
        mods = targets.get(s, [])
        if not mods:
            raise RuntimeError(f"stage{s} has no co-mask targets")
        for mod in mods:
            if isinstance(mod, nn.Conv2d):
                width = mod.out_channels
            elif hasattr(mod, "conv2"):
                width = mod.conv2.out_channels
            elif hasattr(mod, "conv_s1"):
                width = mod.conv_s1.out_channels
            elif hasattr(mod, "out_channels"):
                width = mod.out_channels
            else:
                raise RuntimeError(f"unknown module {type(mod).__name__}")
            if int(width) != int(backend.widths[s]):
                raise RuntimeError(f"stage{s} co-mask width mismatch: {width} vs {backend.widths[s]}")
        print(f"[comask] stage{s} C={backend.widths[s]} hooked_modules={len(mods)}", flush=True)


def verify_zeroed(backend: Backend, drop) -> None:
    """一次前向，确认被删通道输出确实为 0。"""
    seen = {"ok": True, "n": 0}
    probes = []
    targets = backend.comask_targets()
    for s, mods in targets.items():
        idx = drop.get(s)
        if idx is None or idx.numel() == 0:
            continue

        def probe_fn(index):
            def _p(_m, _i, out):
                outs = out if isinstance(out, (tuple, list)) else (out,)
                for o in outs:
                    if torch.is_tensor(o):
                        seen["n"] += 1
                        if float(o[:, index.to(o.device)].abs().max()) != 0.0:
                            seen["ok"] = False
            return _p
        for mod in mods:
            probes.append((mod, probe_fn(idx.long())))
    # 删除钩子先注册，探针后注册，探针看到的是删除后的输出
    hs = attach(backend, drop)
    ps = [mod.register_forward_hook(fn) for mod, fn in probes]
    backend.eval_iou(limit=1)
    clear(ps)
    clear(hs)
    if not seen["ok"] or seen["n"] == 0:
        raise RuntimeError("co-mask knockout self-check failed")
    print(f"[check] co-mask zeroing verified on {seen['n']} outputs", flush=True)


def drop_indices(order: Dict[int, torch.Tensor], ratio: float, widths) -> Dict[int, torch.Tensor]:
    out = {}
    for s, c in enumerate(widths):
        k = max(0, min(c, int(round(c * ratio))))
        out[s] = order[s][:k]
    return out


def main():
    args = parse_args()
    launch = os.getcwd()

    def ab(p):
        return p if os.path.isabs(p) else os.path.abspath(os.path.join(launch, p))

    args.repo = ab(args.repo)
    args.teacher_ckpt = ab(args.teacher_ckpt)
    args.data_root = ab(args.data_root)
    args.out_dir = ab(args.out_dir)
    if args.scores_path:
        args.scores_path = ab(args.scores_path)
    for pth, what in ((args.teacher_ckpt, "teacher"), (args.data_root, "data root")):
        if not os.path.exists(pth):
            raise SystemExit(f"{what} not found: {pth}")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    set_seed(args.seed)

    sys.path.insert(0, args.repo)
    os.chdir(args.repo)
    backend = BACKENDS[args.backbone](args, device)
    model = backend.model
    force_eval(model)
    widths = backend.widths
    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]
    seeds = [int(x) for x in args.random_seeds.split(",") if x.strip()]

    print(f"[env] backbone={args.backbone} dataset={args.dataset} device={device} "
          f"n_test={backend.n_test} widths={widths}", flush=True)
    print(f"[path] teacher={args.teacher_ckpt}", flush=True)
    check_comask(backend)

    # ---- I 评分 ----
    scores_out = os.path.join(args.out_dir, "scores_I.pt")
    if args.scores_path and os.path.isfile(args.scores_path):
        scores_I = load_scores(args.scores_path)
        print(f"[scores] reuse main-run scores: {args.scores_path}", flush=True)
    elif os.path.isfile(scores_out):
        scores_I = load_scores(scores_out)
        print(f"[scores] reuse {scores_out}", flush=True)
    else:
        print("[scores] computing I ...", flush=True)
        snap = snapshot_buffers(model)
        for prm in model.parameters():
            prm.requires_grad_(True)
        scores_I = backend.score(args.alpha, args.score_batches)
        for prm in model.parameters():
            prm.requires_grad_(False)
        restore_buffers(model, snap)
        force_eval(model)
        scores_I = {k: v.detach().float().cpu().flatten() for k, v in scores_I.items()}
        torch.save({"scores": scores_I}, scores_out)
        print(f"[scores] saved {scores_out}", flush=True)
    for s, c in enumerate(widths):
        if scores_I[f"stage{s}"].numel() != c:
            raise SystemExit(f"scores stage{s} length {scores_I[f'stage{s}'].numel()} != {c}")
    scores_l1 = {k: v.float().cpu().flatten() for k, v in backend.l1_scores().items()}

    # 删除顺序：越大越先删
    orders: Dict[str, Dict[int, torch.Tensor]] = {}
    orders["topk_I"] = {s: torch.argsort(scores_I[f"stage{s}"], descending=True) for s in range(len(widths))}
    orders["bottomk_I"] = {s: torch.argsort(scores_I[f"stage{s}"], descending=False) for s in range(len(widths))}
    orders["bottomk_l1"] = {s: torch.argsort(scores_l1[f"stage{s}"], descending=False) for s in range(len(widths))}
    for sd in seeds:
        od = {}
        for s, c in enumerate(widths):
            g = torch.Generator().manual_seed(int(sd) * 7919 + 1000 * s)
            od[s] = torch.randperm(c, generator=g)
        orders[f"random_s{sd}"] = od

    # 自检：Bottom-k by I 的删除集合 = 剪枝 keep 集合的补集（同比例）
    for s, c in enumerate(widths):
        k = int(round(c * 0.3))
        keep = set(torch.topk(scores_I[f"stage{s}"], c - k, largest=True).indices.tolist())
        drop = set(orders["bottomk_I"][s][:k].tolist())
        if keep & drop or len(keep | drop) != c:
            raise RuntimeError(f"bottom-k by I is not the complement of pruning keep at stage{s}")
    print("[check] bottom-k by I == complement of pruning keep indices", flush=True)
    verify_zeroed(backend, drop_indices(orders["bottomk_I"], 0.3, widths))

    cols = ["topk_I", "bottomk_I", "bottomk_l1"] + [f"random_s{sd}" for sd in seeds]
    csv_path = os.path.join(args.out_dir, "knockout.csv")
    done: Dict[float, Dict[str, float]] = {}
    if args.resume and os.path.isfile(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                r = float(row["remove_ratio"])
                done[round(r, 4)] = {k: float(v) for k, v in row.items() if k != "remove_ratio" and v != ""}

    header = ["remove_ratio", "topk_I", "bottomk_I", "bottomk_l1", "random_mean", "random_std"] + \
             [f"random_s{sd}" for sd in seeds]

    def flush():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for r in ratios:
                rec = done.get(round(r, 4))
                if rec is None:
                    continue
                rnd = [rec[f"random_s{sd}"] for sd in seeds]
                mean = float(np.mean(rnd))
                std = float(np.std(rnd, ddof=1)) if len(rnd) > 1 else 0.0
                vals = [rec["topk_I"], rec["bottomk_I"], rec["bottomk_l1"], mean, std] + rnd
                w.writerow([f"{r:.2f}"] + [f"{v:.4f}" for v in vals])

    t_all = time.time()
    total = len(ratios) * len(cols)
    step = 0
    base = None
    for r in ratios:
        key = round(r, 4)
        if key in done and all(c in done[key] for c in cols):
            step += len(cols)
            print(f"[skip] ratio={r:.2f} already done", flush=True)
            continue
        rec = {}
        for col in cols:
            t1 = time.time()
            if abs(r) < 1e-12:
                if base is None:
                    base = backend.eval_iou(args.limit)
                iou = base
            else:
                drop = drop_indices(orders[col], r, widths)
                hs = attach(backend, drop)
                try:
                    iou = backend.eval_iou(args.limit)
                finally:
                    clear(hs)
            rec[col] = iou
            step += 1
            el = time.time() - t_all
            eta = el / step * (total - step)
            print(f"[knock] {step}/{total} ratio={r:.2f} {col:<12s} IoU={iou:.4f} "
                  f"({time.time()-t1:.1f}s) ETA={int(eta//60)}m{int(eta%60):02d}s", flush=True)
        done[key] = rec
        flush()

    meta = {
        "backbone": args.backbone,
        "dataset": args.dataset,
        "teacher": args.teacher_ckpt,
        "scores": args.scores_path or scores_out,
        "random_seeds": seeds,
        "l1_direction": "bottom-k (remove smallest l1)",
        "random": "nested permutation per seed",
        "comask": "same drop indices for all co-masked producers of a stage",
        "eval_mode": True,
        "widths": widths,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[save] {csv_path}", flush=True)


if __name__ == "__main__":
    main()
