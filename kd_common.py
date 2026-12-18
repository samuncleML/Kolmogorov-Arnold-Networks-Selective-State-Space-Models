"""Shared helpers for the U-Net++ -> KMPUNet distillation pipeline.

Place this file (and train_teacher.py / distill_student.py) next to train.py inside KM_Unet/.
It reuses src/dataset.py and src/archs.py and does NOT modify them.
"""
import os
import random
from glob import glob

os.environ.setdefault('ALBUMENTATIONS_DISABLE_VERSION_CHECK', '1')

import albumentations as A
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from src.dataset import Dataset


def seed_all(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


# ----------------------------------------------------------------------------- data
def get_splits(data_dir, dataset, dataseed, img_ext='.png'):
    """Same split as train.py: sorted ids, 80/20, random_state=dataseed.
    The teacher MUST be trained on the same train split the student uses."""
    img_dir = os.path.join(data_dir, dataset, 'images')
    mask_dir = os.path.join(data_dir, dataset, 'masks')
    splits_csv = os.path.join(data_dir, dataset, 'splits.csv')
    if os.path.isfile(splits_csv):                       # written by scripts/prepare_merged_data.py
        import pandas as pd
        df = pd.read_csv(splits_csv)
        train_ids = sorted(df.loc[df.split == 'train', 'id'].astype(str))
        val_ids = sorted(df.loc[df.split == 'val', 'id'].astype(str))
        print(f'using {splits_csv}')
        return img_dir, mask_dir, train_ids, val_ids
    ids = sorted(glob(os.path.join(img_dir, '*' + img_ext)))
    ids = [os.path.splitext(os.path.basename(p))[0] for p in ids]
    train_ids, val_ids = train_test_split(ids, test_size=0.2, random_state=dataseed)
    return img_dir, mask_dir, train_ids, val_ids


def build_transforms(size, aug='repo'):
    if aug == 'repo':          # identical to train.py
        train_tf = [A.RandomRotate90(), A.HorizontalFlip()]
    elif aug == 'ultrasound':  # milder geometry, plus intensity changes (probe is always at the top)
        train_tf = [
            A.HorizontalFlip(),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        ]
    else:
        raise ValueError(aug)
    train_t = A.Compose(train_tf + [A.Resize(size, size), A.Normalize()])
    val_t = A.Compose([A.Resize(size, size), A.Normalize()])
    return train_t, val_t


def build_loaders(args, img_ext='.png', mask_ext='.png'):
    img_dir, mask_dir, train_ids, val_ids = get_splits(args.data_dir, args.dataset, args.dataseed, img_ext)
    train_t, val_t = build_transforms(args.input_size, args.aug)
    skip_empty = getattr(args, 'skip_empty_masks', False)
    mk = lambda ids, tf: Dataset(ids, img_dir, mask_dir, img_ext, mask_ext, 1, transform=tf,
                                 skip_missing_masks=True, skip_empty_masks=skip_empty)
    train_loader = torch.utils.data.DataLoader(
        mk(train_ids, train_t), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        mk(val_ids, val_t), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, drop_last=False)
    print(f'train: {len(train_loader.dataset)} images | val: {len(val_loader.dataset)} images')
    return train_loader, val_loader


# ----------------------------------------------------------------------------- losses
def seg_loss(logits, target):
    """0.5*BCE (all images) + Dice (lesion images only, so empty-mask images don't add a noisy term)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    has = (target.sum((1, 2, 3)) > 0).float()
    dice = (dice * has).sum() / has.sum().clamp(min=1)
    return 0.5 * bce + dice


def kd_term(s_logits, t_logits, T=3.0):
    """Soft-label distillation for binary segmentation (teacher is frozen / no grad)."""
    t_soft = torch.sigmoid(t_logits / T)
    return F.binary_cross_entropy_with_logits(s_logits / T, t_soft) * (T * T)


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, loader, device, thr=0.5, min_fp_pixels=1):
    """Returns per-image mean IoU/Dice on lesion images, pooled IoU, and the false-positive rate
    on normal (empty-mask) images = share of normal images where >= min_fp_pixels pixels are predicted."""
    model.eval()
    ious, dices = [], []
    tot_i = tot_u = 0.0
    n_normal = n_normal_fp = 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        pred = (torch.sigmoid(out) > thr).float()
        inter = (pred * y).sum((1, 2, 3))
        ps, ts = pred.sum((1, 2, 3)), y.sum((1, 2, 3))
        union = ps + ts - inter
        has = ts > 0
        ious += ((inter + 1e-7) / (union + 1e-7))[has].tolist()
        dices += ((2 * inter + 1e-7) / (ps + ts + 1e-7))[has].tolist()
        tot_i += inter.sum().item()
        tot_u += union.sum().item()
        n_normal += (~has).sum().item()
        n_normal_fp += ((~has) & (ps >= min_fp_pixels)).sum().item()
    return {
        'iou': float(np.mean(ious)) if ious else 0.0,            # per-image mean, lesion images only
        'dice': float(np.mean(dices)) if dices else 0.0,
        'iou_pooled': tot_i / max(tot_u, 1.0),                   # dataset-level (closer to train.py's metric)
        'fp_rate_normal': (n_normal_fp / n_normal) if n_normal else float('nan'),
        'n_lesion': len(ious),
        'n_normal': n_normal,
    }


def warmup_cosine(optimizer, warmup, total, min_ratio=0.01):
    import math
    def f(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        t = (epoch - warmup) / max(total - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)
