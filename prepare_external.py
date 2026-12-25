"""Convert an external test set (e.g. BUS-UCLM from Kaggle) into the layout the evaluation script expects:
   <out>/images/<id>.png, <out>/masks/0/<id>.png (binary), <out>/splits.csv (every image: split='test').

    python scripts/prepare_external.py --root /kaggle/input/<bus-uclm> --out data/busuclm --name busuclm

* Images and masks are found recursively and paired by name ('x.png' <-> 'x.png' in a masks folder, or 'x_mask.png').
  A file is a mask if it sits in a folder called mask/masks/label/labels/gt/... or its name ends in '_mask'.
* BUS-UCLM masks are colour coded (green = benign, red = malignant, black = background). The binary mask is
  "any non-black pixel"; the class written to splits.csv is 'malignant' if any red, else 'benign' if any green,
  else 'normal' (empty mask). Grey-scale masks get the class 'lesion'.
* Images without a mask are skipped (and listed).
"""
import argparse
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_from_merged import IMG_EXT, is_mask, norm_key  # noqa: E402


def mask_class(m_bgr):
    b, g, r = m_bgr[..., 0].astype(int), m_bgr[..., 1].astype(int), m_bgr[..., 2].astype(int)
    colour = (np.abs(r - g) > 60) | (np.abs(g - b) > 60) | (np.abs(r - b) > 60)
    if not (m_bgr.max(axis=2) > 0).any():
        return 'normal'
    if not colour.any():
        return 'lesion'                                  # grey-scale mask: no benign/malignant information
    red = ((r > 128) & (g < 128) & (b < 128)).any()
    green = ((g > 128) & (r < 128) & (b < 128)).any()
    return 'malignant' if red else ('benign' if green else 'lesion')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', default='data/busuclm')
    ap.add_argument('--name', default='busuclm', help="value of the 'source' column and prefix of the new ids")
    a = ap.parse_args()

    images, masks = {}, defaultdict(list)
    for dirpath, _, files in os.walk(a.root):
        rel = os.path.relpath(dirpath, a.root).split(os.sep)
        for fn in files:
            stem, ext = os.path.splitext(fn)
            if ext.lower() not in IMG_EXT:
                continue
            mk = is_mask(rel, stem)
            key = norm_key(stem, mk)
            if mk:
                masks[key].append(os.path.join(dirpath, fn))
            else:
                images.setdefault(key, os.path.join(dirpath, fn))
    print(f'found {len(images)} images and {sum(len(v) for v in masks.values())} mask files')

    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'masks', '0'), exist_ok=True)
    rows, no_mask = [], []
    for key in sorted(images):
        if key not in masks:
            no_mask.append(key)
            continue
        img = cv2.imread(images[key], cv2.IMREAD_COLOR)
        if img is None:
            no_mask.append(key + ' (unreadable image)')
            continue
        union = np.zeros(img.shape[:2], np.uint8)
        cls = 'normal'
        for mp in masks[key]:
            m = cv2.imread(mp, cv2.IMREAD_COLOR)
            if m is None:
                continue
            if m.shape[:2] != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            union |= (m.max(axis=2) > 0).astype(np.uint8)
            c = mask_class(m)
            if c == 'malignant' or (c in ('benign', 'lesion') and cls in ('normal',)):
                cls = c
        uid = f'{a.name}_' + ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in os.path.splitext(os.path.basename(images[key]))[0])
        cv2.imwrite(os.path.join(a.out, 'images', uid + '.png'), img)
        cv2.imwrite(os.path.join(a.out, 'masks', '0', uid + '.png'), union * 255)
        rows.append({'id': uid, 'source': a.name, 'cls': cls, 'has_lesion': int(union.any()), 'split': 'test'})

    df = pd.DataFrame(rows)
    print(f'written: {len(df)} pairs | images with NO mask (skipped): {len(no_mask)} {no_mask[:5]}')
    if not len(df):
        raise SystemExit('No image/mask pairs matched: print the folder tree and the file names so the matching can be adapted.')
    df.to_csv(os.path.join(a.out, 'splits.csv'), index=False)
    print(df.groupby('cls').size().to_string())


if __name__ == '__main__':
    main()
