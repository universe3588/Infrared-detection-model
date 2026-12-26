import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_iou_loss(pred, target, weight=None, smooth=1.0):
    """
    SoftIoU on logits. Optional spatial weight in [0,1], same shape as target.
    """
    pred = torch.sigmoid(pred)
    if weight is None:
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        return 1.0 - (intersection + smooth) / (union + smooth)

    w = weight
    intersection = (pred * target * w).sum()
    union = (pred * w).sum() + (target * w).sum() - intersection
    return 1.0 - (intersection + smooth) / (union + smooth)


def make_target_region_weight(mask, dilate=3, bg_weight=0.05):
    """
    Build a spatial weight map that emphasizes target neighborhood.
    mask: (B,1,H,W) in {0,1} or [0,1]
    bg_weight: weight on pixels outside the dilated target neighborhood.
    """
    bg_weight = float(bg_weight)
    if bg_weight >= 1.0:
        return torch.ones_like(mask)
    if dilate <= 0:
        region = torch.clamp(mask, 0.0, 1.0)
        return bg_weight + (1.0 - bg_weight) * region

    # avg_pool as cheap dilation approximation on soft/hard masks
    k = 2 * dilate + 1
    pooled = F.avg_pool2d(mask, kernel_size=k, stride=1, padding=dilate)
    region = (pooled > 0).float()
    # background gets a smaller weight so gradients are not entirely zero outside
    weight = bg_weight + (1.0 - bg_weight) * region
    return weight


class RegionSoftIoULoss(nn.Module):
    def __init__(self, dilate=3, bg_weight=0.05):
        super().__init__()
        self.dilate = dilate
        self.bg_weight = float(bg_weight)

    def forward(self, pred, target):
        if self.bg_weight >= 1.0:
            return soft_iou_loss(pred, target)
        weight = make_target_region_weight(target, self.dilate, bg_weight=self.bg_weight)
        return soft_iou_loss(pred, target, weight=weight)


def target_fill_loss(pred, target, thr=0.5):
    """Lift only the GT pixels still below threshold, so split targets reconnect.

    Pixels already above threshold are left alone. A plain BCE on every GT pixel
    keeps pushing confident target responses higher and dilates the mask.
    """
    prob = torch.sigmoid(pred)
    pos = target > 0.5
    low = pos & (prob < thr)
    if low.sum() == 0:
        return pred.sum() * 0.0
    return (thr - prob[low]).mean()


def background_leak_loss(pred, target, dilate=3):
    """Penalize probability outside a dilated GT neighborhood."""
    prob = torch.sigmoid(pred)
    if dilate > 0:
        k = 2 * dilate + 1
        region = (F.avg_pool2d(target, kernel_size=k, stride=1, padding=dilate) > 0).float()
    else:
        region = (target > 0.5).float()
    bg = region < 0.5
    if bg.sum() == 0:
        return pred.sum() * 0.0
    return prob[bg].mean()


def teacher_connect_loss(student_logits, teacher_logits, thr=0.5):
    """Lift student pixels that the teacher already marks as target.

    Only pixels still below threshold are penalized, so confident student
    responses are not pushed higher and the mask is less likely to dilate.
    """
    student = torch.sigmoid(student_logits)
    teacher = torch.sigmoid(teacher_logits).detach()
    low = (teacher > thr) & (student < thr)
    if low.sum() == 0:
        return student_logits.sum() * 0.0
    return (thr - student[low]).mean()


def teacher_logit_pair_loss(student_logits, teacher_logits, thr=0.5):
    """Paired logit constraint that still moves saturated pixels.

    Lift student logits where the teacher marks a target and the student is
    still on the background side of 0. Suppress student logits where the
    teacher marks background and the student is still on the target side.
    The two sides are averaged equally so a large background set cannot
    drown the sparse split-target pixels. BCE-with-logits keeps a usable
    gradient after sigmoid has already saturated.
    """
    teacher_prob = torch.sigmoid(teacher_logits.detach())
    lift = (teacher_prob > thr) & (student_logits < 0)
    suppress = (teacher_prob < thr) & (student_logits > 0)
    terms = []
    if lift.any():
        terms.append(
            F.binary_cross_entropy_with_logits(
                student_logits[lift],
                torch.ones_like(student_logits[lift]),
            )
        )
    if suppress.any():
        terms.append(
            F.binary_cross_entropy_with_logits(
                student_logits[suppress],
                torch.zeros_like(student_logits[suppress]),
            )
        )
    if not terms:
        return student_logits.sum() * 0.0
    return sum(terms) / len(terms)


def hard_negative_logit_loss(
    student_logits,
    teacher_logits,
    target,
    teacher_max=-3.0,
    student_min=-1.0,
):
    """One-sided hard-negative suppression on the final mask.

    Select background pixels that the teacher already suppresses
    (teacher logit < teacher_max) and that the student still scores high
    (student logit > student_min). Push those student logits toward 0 with
    BCE-with-logits. Do not match the teacher's extreme negatives, and do
    not lift target pixels. Once a pixel falls to student_min, it leaves
    the mask and the gradient stops.
    """
    teacher = teacher_logits.detach()
    hard = (target < 0.5) & (teacher < teacher_max) & (student_logits > student_min)
    if hard.sum() == 0:
        return student_logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        student_logits[hard],
        torch.zeros_like(student_logits[hard]),
    )


def kd_logits_loss(student_logits, teacher_logits, T=1.0):
    """MSE on sigmoid masks (stable for segmentation KD)."""
    s = torch.sigmoid(student_logits / T)
    t = torch.sigmoid(teacher_logits / T).detach()
    return F.mse_loss(s, t)


def prediction_loss(preds, labels, criterion, deep_supervision=True):
    if deep_supervision and isinstance(preds, (list, tuple)):
        loss = 0.0
        for p in preds:
            loss = loss + criterion(p, labels)
        return loss / len(preds)
    if isinstance(preds, (list, tuple)):
        preds = preds[-1]
    return criterion(preds, labels)


def take_final(preds):
    if isinstance(preds, (list, tuple)):
        return preds[-1]
    return preds
