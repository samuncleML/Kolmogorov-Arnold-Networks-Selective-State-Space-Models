"""Evaluate a trained teacher (U-Net++) or student (KMPUNet) checkpoint on the validation split.

    python evaluate_checkpoint.py --kind teacher --ckpt outputs/teacher_unetpp_resnet34/teacher_best.pth \
        --dataset merged --data_dir data --out outputs/eval_teacher
    python evaluate_checkpoint.py --kind student --ckpt outputs/student_kd/student_best.pth \
        --dataset merged --data_dir data --out outputs/eval_student_kd
    # external test set prepared with scripts/prepare_external.py (every image is evaluated):
    python evaluate_checkpoint.py --kind student --ckpt outputs/student_kd/student_best.pth \
        --dataset busuclm --data_dir data --split all --out outputs/eval_uclm_student

Writes <out>/summary.csv (overall, per source, per class), <out>/per_image.csv and <out>/overlays.png
(worst lesion images, normal images with false positives, a few random ones).
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from eval_utils import pick_indices, save_overlays, summarize
from kd_common import IMAGENET_NORM, build_teacher, build_transforms, get_splits
from src import archs
from src.dataset import Dataset



def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', required=True, choices=['teacher', 'student'])
    p.add_argument('--ckpt', required=True)
    p.add_argument('--dataset', default='busi_busbra')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--out', required=True)
    p.add_argument('--split', default='val', choices=['val', 'train', 'all'],
                   help="'all' = every image listed in <data_dir>/<dataset>/splits.csv (or every image in images/): use it for an external test set")
    p.add_argument('--input_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--dataseed', type=int, default=2981)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--thr', type=float, default=0.5)
    p.add_argument('--n_vis', type=int, default=8)
    p.add_argument('--skip_empty_masks', action='store_true')
    return p.parse_args()


def load_model(kind, path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if kind == 'teacher':
        m = build_teacher(ck.get('arch', 'UnetPlusPlus'), ck.get('encoder', 'resnet34'), None)
    else:
        a = ck.get('args', {})
        m = archs.__dict__[a.get('arch', 'KMPUNet')](
            a.get('num_classes', 1), a.get('input_channels', 3), False,
            base_channels=a.get('base_channels', 8), groups=a.get('groups', 4), d_state=a.get('d_state', 16),
            embed_dims=[128, 160, 256], no_kan=a.get('no_kan', False))
    m.load_state_dict(ck['model'])
    norm = ck.get('norm') or IMAGENET_NORM          # checkpoints from before this option used the ImageNet defaults
    print(f'loaded {kind} checkpoint (epoch {ck.get("epoch")}); stored val metrics: {ck.get("val")}; input norm {norm}')
    return m.to(device).eval(), norm


@torch.no_grad()
def predict(model, x):
    out = model(x)
    out = out[-1] if isinstance(out, (list, tuple)) else out
    return torch.sigmoid(out)


def main():
    a = parse()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(a.out, exist_ok=True)
    img_dir, mask_dir, train_ids, val_ids = get_splits(a.data_dir, a.dataset, a.dataseed)
    if a.split == 'all':
        csv_path = os.path.join(a.data_dir, a.dataset, 'splits.csv')
        if os.path.isfile(csv_path):
            ids = sorted(pd.read_csv(csv_path)['id'].astype(str))
        else:
            ids = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith('.png'))
    else:
        ids = val_ids if a.split == 'val' else train_ids
    model, norm = load_model(a.kind, a.ckpt, device)       # the checkpoint knows which mean/std it was trained with
    _, val_t = build_transforms(a.input_size, 'repo', norm)
    ds = Dataset(ids, img_dir, mask_dir, '.png', '.png', 1, transform=val_t,
                 skip_missing_masks=True, skip_empty_masks=a.skip_empty_masks)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)

    rows = []
    k = 0
    for x, y, _ in loader:
        p = predict(model, x.to(device))
        pred = (p > a.thr).float().cpu()
        inter = (pred * y).sum((1, 2, 3)).numpy()
        ps, ts = pred.sum((1, 2, 3)).numpy(), y.sum((1, 2, 3)).numpy()
        union = ps + ts - inter
        for j in range(x.size(0)):
            rows.append({'id': ds.img_ids[k], 'gt_px': ts[j], 'pred_px': ps[j], 'inter': inter[j], 'union': union[j],
                         'iou': (inter[j] + 1e-7) / (union[j] + 1e-7), 'dice': (2 * inter[j] + 1e-7) / (ps[j] + ts[j] + 1e-7)})
            k += 1
    df = pd.DataFrame(rows)

    meta_path = os.path.join(a.data_dir, a.dataset, 'splits.csv')
    if os.path.isfile(meta_path):
        meta = pd.read_csv(meta_path)[['id', 'source', 'cls']]
        df = df.merge(meta, on='id', how='left')
    for c, default in (('source', 'all'), ('cls', 'all')):
        if c not in df.columns:
            df[c] = default
        df[c] = df[c].fillna(default)

    summ = summarize(df)
    summ.to_csv(os.path.join(a.out, 'summary.csv'), index=False)
    df.to_csv(os.path.join(a.out, 'per_image.csv'), index=False)
    pd.set_option('display.width', 200)
    print(summ.round(4).to_string(index=False))

    items = []
    for i in pick_indices(df, a.n_vis):
        x, y, _ = ds[i]
        p = predict(model, x.unsqueeze(0).to(device))[0, 0].cpu().numpy() > a.thr
        img = np.clip((x.permute(1, 2, 0).numpy() * np.array(norm['std']) + np.array(norm['mean'])) * 255, 0, 255).astype(np.uint8)
        items.append({'title': f'{df.id[i]}  IoU {df.iou[i]:.2f}', 'img': img, 'gt': y[0].numpy() > 0.5, 'pred': p})
    if items:
        save_overlays(items, os.path.join(a.out, 'overlays.png'))
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
