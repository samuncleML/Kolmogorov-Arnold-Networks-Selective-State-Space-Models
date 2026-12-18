"""Normalise an ALREADY-MERGED BUSI + BUS-BRA folder (e.g. a Kaggle dataset you uploaded) into the layout
the training scripts expect:  <out>/images/<id>.png, <out>/masks/0/<id>.png, <out>/splits.csv

    python scripts/prepare_from_merged.py --root /kaggle/input/<slug>/merged --out data/busi_busbra

It does not assume one exact layout. It scans --root recursively and
  * treats a file as a MASK if it sits under a folder named mask/masks/label/labels/gt/... or its name ends in
    '_mask' / '_mask_N' or starts with 'mask'; everything else with an image extension is an IMAGE
    (non-image files such as 'Home - Shortcut.lnk' are ignored);
  * pairs them by name:  'benign (1).png' <-> 'benign (1).png' | 'benign (1)_mask.png' | 'benign (1)_mask_1.png',
                         'bus_0001-l.png' <-> 'mask_0001-l.png'; several masks of one image are OR-ed together;
  * skips images with no mask (lists them), optionally also blank masks (--skip_empty);
  * writes splits.csv (BUS-BRA patient-level folds if bus_data.csv + 5-fold-cv.csv are found under --root,
    BUSI duplicate-grouped; otherwise a random image-level split for BUS-BRA with a warning).
"""
import argparse
import os
import re
import sys
from collections import defaultdict

import cv2
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_merged_data import combine_masks, make_splits, save_pair  # noqa: E402

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
MASK_DIRS = {'mask', 'masks', 'label', 'labels', 'gt', 'groundtruth', 'ground_truth', 'annotation', 'annotations', 'seg', 'segmentation'}
BUSI_PAT = re.compile(r'^(benign|malignant|normal) \((\d+)\)$')


def is_mask(rel_dir_parts, stem):
    s = stem.lower()
    if any(p.lower() in MASK_DIRS for p in rel_dir_parts):
        return True
    return bool(re.search(r'_mask(_\d+)?$', s)) or s.startswith('mask')


def norm_key(stem, mask):
    k = stem.lower()
    if mask:
        k = re.sub(r'_mask(_\d+)?$', '', k)
        if k.startswith('mask'):
            k = 'bus' + k[4:]            # mask_0001-l -> bus_0001-l
    return k


def make_uid(stem):
    m = BUSI_PAT.match(stem)
    if m:
        return f'busi_{m.group(1)}_{m.group(2)}', 'busi', m.group(1)
    if stem.lower().startswith('bus_'):
        return 'busbra_' + stem[4:], 'busbra', 'unknown'
    safe = re.sub(r'[^A-Za-z0-9_-]+', '_', stem).strip('_')
    return 'other_' + safe, 'other', 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', default='data/busi_busbra')
    ap.add_argument('--skip_empty', action='store_true')
    ap.add_argument('--val_fold', type=int, default=1)
    ap.add_argument('--dup_hamming', type=int, default=2)
    ap.add_argument('--seed', type=int, default=2981)
    a = ap.parse_args()

    images, masks, ignored = {}, defaultdict(list), defaultdict(int)
    dup_images = 0
    csvs = {}
    for dirpath, _, files in os.walk(a.root):
        rel = os.path.relpath(dirpath, a.root).split(os.sep)
        for fn in files:
            stem, ext = os.path.splitext(fn)
            full = os.path.join(dirpath, fn)
            if ext.lower() == '.csv':
                csvs[fn] = full
            if ext.lower() not in IMG_EXT:
                ignored[ext.lower() or '(no ext)'] += 1
                continue
            mk = is_mask(rel, stem)
            key = norm_key(stem, mk)
            if mk:
                masks[key].append(full)
            elif key in images:
                dup_images += 1
            else:
                images[key] = full
    print(f'found {len(images)} images and {sum(len(v) for v in masks.values())} mask files | ignored non-image files: {dict(ignored)}')
    if dup_images:
        print(f'WARNING: {dup_images} image files share a name with another image (first one kept)')

    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'masks', '0'), exist_ok=True)
    rows, no_mask, empty, multi = [], [], [], 0
    for key in sorted(images):
        stem = os.path.splitext(os.path.basename(images[key]))[0]
        uid, source, cls = make_uid(stem)
        if key not in masks:
            no_mask.append(stem)
            continue
        img = cv2.imread(images[key], cv2.IMREAD_COLOR)
        if img is None:
            no_mask.append(stem + ' (unreadable image)')
            continue
        mask = combine_masks(masks[key], img.shape)
        multi += len(masks[key]) > 1
        if a.skip_empty and not mask.any():
            empty.append(uid)
            continue
        save_pair(a.out, uid, img, mask)
        rows.append({'id': uid, 'source': source, 'cls': cls, 'has_lesion': int(mask.any()), 'fold': -1})
    unmatched_masks = sorted(set(masks) - set(images))
    print(f'written: {len(rows)} pairs | images with NO mask (skipped): {len(no_mask)} {no_mask[:5]}')
    print(f'masks with no image: {len(unmatched_masks)} {unmatched_masks[:5]} | images with several masks merged: {multi}')
    if not rows:
        raise SystemExit('No image/mask pairs matched. Show me the printed tree/names above so the matching rules can be adapted.')

    df = pd.DataFrame(rows)
    have_folds = False
    if 'bus_data.csv' in csvs and '5-fold-cv.csv' in csvs:
        t, k = pd.read_csv(csvs['bus_data.csv']), pd.read_csv(csvs['5-fold-cv.csv'])
        if len(t) == len(k) and 'ID' in t.columns and 'kFold' in k.columns:
            fold_of = dict(zip(('busbra_' + t['ID'].astype(str).str[4:]), k['kFold'].astype(int)))
            hist = dict(zip(('busbra_' + t['ID'].astype(str).str[4:]), t.get('Histology', pd.Series(['unknown'] * len(t))).astype(str)))
            b = df.source == 'busbra'
            df.loc[b, 'fold'] = df.loc[b, 'id'].map(fold_of).fillna(-1).astype(int)
            df.loc[b, 'cls'] = df.loc[b, 'id'].map(hist).fillna('unknown').str.lower()
            have_folds = bool(b.any()) and bool((df.loc[b, 'fold'] >= 0).all())
    if not have_folds:
        print('NOTE: BUS-BRA patient-level fold files (bus_data.csv + 5-fold-cv.csv) not found under --root.')
    df = make_splits(df, a.out, a.seed, a.val_fold, a.dup_hamming, have_folds)
    df.to_csv(os.path.join(a.out, 'splits.csv'), index=False)
    print('\n', df.groupby(['source', 'split']).size().unstack(fill_value=0))
    print('\n', df.groupby(['source', 'split', 'has_lesion']).size().unstack(fill_value=0))


if __name__ == '__main__':
    main()
