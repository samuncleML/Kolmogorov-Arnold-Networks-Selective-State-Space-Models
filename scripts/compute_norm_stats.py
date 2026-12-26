"""Per-channel mean / std of the TRAINING images of a prepared dataset, for input normalisation.

    python scripts/compute_norm_stats.py --data_dir data --dataset merged

Writes <data_dir>/<dataset>/norm_stats.json. Statistics use only the images whose split is 'train' in splits.csv
(validation and test images must not influence preprocessing), are computed on images resized to --size
(like the training pipeline), in RGB order with pixel values scaled to [0, 1] (like albumentations' Normalize).
Per-source statistics are printed so you can see how different the source datasets are.
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

IMAGENET = {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}


def accumulate(paths, size):
    s = np.zeros(3, np.float64)
    ss = np.zeros(3, np.float64)
    n = 0
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float64) / 255.0
        s += img.sum((0, 1))
        ss += (img ** 2).sum((0, 1))
        n += img.shape[0] * img.shape[1]
    return s, ss, n


def finish(s, ss, n):
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    return mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--split', default='train')
    a = ap.parse_args()

    root = os.path.join(a.data_dir, a.dataset)
    img_dir = os.path.join(root, 'images')
    csv = os.path.join(root, 'splits.csv')
    if os.path.isfile(csv):
        df = pd.read_csv(csv)
        df = df[df.split == a.split]
        ids, sources = df['id'].astype(str).tolist(), (df['source'].tolist() if 'source' in df.columns else ['all'] * len(df))
    else:
        print('WARNING: no splits.csv - using ALL images (this includes validation images).')
        ids = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith('.png'))
        sources = ['all'] * len(ids)
    paths = [os.path.join(img_dir, i + '.png') for i in ids]

    s, ss, n = accumulate(paths, a.size)
    mean, std = finish(s, ss, n)
    out = {'mean': [round(float(x), 6) for x in mean], 'std': [round(float(x), 6) for x in std],
           'channel_order': 'RGB', 'size': a.size, 'split': a.split, 'n_images': len(paths)}
    with open(os.path.join(root, 'norm_stats.json'), 'w') as f:
        json.dump(out, f, indent=1)

    fmt = lambda v: '[' + ', '.join(f'{x:.4f}' for x in v) + ']'
    print(f'{len(paths)} {a.split} images -> mean {fmt(mean)} std {fmt(std)}')
    print(f'ImageNet defaults (what the pipeline used so far): mean {fmt(IMAGENET["mean"])} std {fmt(IMAGENET["std"])}')
    for src in sorted(set(sources)):
        p = [pp for pp, ss_ in zip(paths, sources) if ss_ == src]
        m, sd = finish(*accumulate(p, a.size))
        print(f'  {src:>8} ({len(p):>4} images): mean {fmt(m)} std {fmt(sd)}')
    print(f'saved {os.path.join(root, "norm_stats.json")}')


if __name__ == '__main__':
    main()
