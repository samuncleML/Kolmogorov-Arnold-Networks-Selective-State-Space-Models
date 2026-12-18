"""Build data/busi_busbra (images/, masks/0/, splits.csv) from raw BUSI and BUS-BRA.

    python scripts/prepare_merged_data.py --busi_root /kaggle/input/<busi-dataset> \
        --busbra_root /kaggle/input/<busbra-dataset> --out data/busi_busbra

What it does
  * BUSI: pairs 'benign (n).png' with 'benign (n)_mask.png'; ORs extra masks ('_mask_1', ...) into one mask.
  * BUS-BRA: pairs 'bus_XXXX-l.png' with 'mask_XXXX-l.png'.
  * Images with NO mask file are skipped (and listed). --skip_empty also drops images whose mask is blank.
  * Masks are binarised to 0/255 and resized (nearest) to the image size if the shapes differ.
  * Split (written to splits.csv; the training scripts use it automatically):
      - BUS-BRA: the authors' patient-level k-fold file if found (fold --val_fold is validation),
        otherwise a random image-level split (WARNING: patients can leak).
      - BUSI: near-duplicate images are grouped (dHash) and kept in the same split; stratified by class.
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def read_gray(p):
    return cv2.imread(p, cv2.IMREAD_GRAYSCALE)


def dhash(gray, size=8):
    r = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (r[:, 1:] > r[:, :-1]).flatten()


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def combine_masks(paths, shape):
    out = np.zeros(shape[:2], np.uint8)
    for p in paths:
        m = read_gray(p)
        if m is None:
            continue
        if m.shape != out.shape:
            m = cv2.resize(m, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
        out |= (m > 0).astype(np.uint8)
    return out * 255


def save_pair(out, uid, img, mask):
    cv2.imwrite(os.path.join(out, 'images', uid + '.png'), img)
    cv2.imwrite(os.path.join(out, 'masks', '0', uid + '.png'), mask)


def load_busi(root, out, skip_empty, rows, report):
    pat = re.compile(r'^(benign|malignant|normal) \((\d+)\)(?:_mask(?:_(\d+))?)?$')
    imgs, masks = {}, defaultdict(list)
    for f in glob.glob(os.path.join(root, '**', '*.png'), recursive=True):
        stem = os.path.basename(f)[:-4]
        m = pat.match(stem)
        if not m:
            continue
        key = (m.group(1), int(m.group(2)))
        if '_mask' in stem:
            masks[key].append(f)
        else:
            imgs[key] = f
    n_ok = 0
    for key in sorted(imgs):
        cls, num = key
        uid = f'busi_{cls}_{num}'
        if not masks.get(key):
            report['no_mask'].append(uid)
            continue
        img = cv2.imread(imgs[key], cv2.IMREAD_COLOR)
        mask = combine_masks(masks[key], img.shape)
        if len(masks[key]) > 1:
            report['multi_mask'] += 1
        if skip_empty and not mask.any():
            report['empty'].append(uid)
            continue
        save_pair(out, uid, img, mask)
        rows.append({'id': uid, 'source': 'busi', 'cls': cls, 'has_lesion': int(mask.any())})
        n_ok += 1
    print(f'BUSI: {n_ok} image/mask pairs written')


def load_busbra(root, out, skip_empty, rows, report, val_fold):
    imgs, masks = {}, {}
    for f in glob.glob(os.path.join(root, '**', '*.png'), recursive=True):
        stem = os.path.basename(f)[:-4]
        if stem.startswith('bus_'):
            imgs[stem] = f
        elif stem.startswith('mask_') or stem.startswith('mask'):
            masks[stem] = f
    # authors' metadata + patient-level k-fold partition (rows are aligned)
    fold_of, hist_of = {}, {}
    csvs = {os.path.basename(f): f for f in glob.glob(os.path.join(root, '**', '*.csv'), recursive=True)}
    if 'bus_data.csv' in csvs and '5-fold-cv.csv' in csvs:
        t = pd.read_csv(csvs['bus_data.csv'])
        k = pd.read_csv(csvs['5-fold-cv.csv'])
        if len(t) == len(k) and 'ID' in t.columns and 'kFold' in k.columns:
            fold_of = dict(zip(t['ID'].astype(str), k['kFold'].astype(int)))
            if 'Histology' in t.columns:
                hist_of = dict(zip(t['ID'].astype(str), t['Histology'].astype(str)))
    n_ok = 0
    for stem in sorted(imgs):
        uid = 'busbra_' + stem[4:]
        mstem = 'mask' + stem[3:]               # bus_0001-l -> mask_0001-l
        if mstem not in masks:
            report['no_mask'].append(uid)
            continue
        img = cv2.imread(imgs[stem], cv2.IMREAD_COLOR)
        mask = combine_masks([masks[mstem]], img.shape)
        if skip_empty and not mask.any():
            report['empty'].append(uid)
            continue
        save_pair(out, uid, img, mask)
        rows.append({'id': uid, 'source': 'busbra', 'cls': hist_of.get(stem, 'unknown').lower(),
                     'has_lesion': int(mask.any()), 'fold': fold_of.get(stem, -1)})
        n_ok += 1
    print(f'BUS-BRA: {n_ok} image/mask pairs written | patient-level folds found: {bool(fold_of)}')
    return bool(fold_of)


def make_splits(df, out, seed, val_fold, dup_hamming, have_folds):
    df['split'] = 'train'
    # ---- BUS-BRA
    b = df.source == 'busbra'
    if have_folds and (df.loc[b, 'fold'] >= 0).all():
        df.loc[b & (df.fold == val_fold), 'split'] = 'val'
    elif b.any():
        print('WARNING: BUS-BRA fold files not found -> random IMAGE-level split; patients may leak across splits.')
        _, v = train_test_split(df[b].index, test_size=0.2, random_state=seed)
        df.loc[v, 'split'] = 'val'
    # ---- BUSI: group near-duplicates so they stay in the same split
    s = df[df.source == 'busi']
    if len(s):
        hashes = [dhash(cv2.imread(os.path.join(out, 'images', i + '.png'), cv2.IMREAD_GRAYSCALE)) for i in s.id]
        H = np.array(hashes)
        dsu = DSU(len(s))
        for i in range(len(s)):
            d = (H[i + 1:] != H[i]).sum(1)
            for j in np.nonzero(d <= dup_hamming)[0]:
                dsu.union(i, i + 1 + j)
        groups = np.array([dsu.find(i) for i in range(len(s))])
        print(f'BUSI: {len(s)} images in {len(set(groups))} duplicate-groups (dHash Hamming <= {dup_hamming})')
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        _, val_idx = next(sgkf.split(np.zeros(len(s)), s.cls.values, groups))
        df.loc[s.index[val_idx], 'split'] = 'val'
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--busi_root', required=True)
    ap.add_argument('--busbra_root', required=True)
    ap.add_argument('--out', default='data/busi_busbra')
    ap.add_argument('--skip_empty', action='store_true', help='also drop images whose mask is blank (BUSI normal images)')
    ap.add_argument('--val_fold', type=int, default=1, help="BUS-BRA 5-fold: this fold is validation")
    ap.add_argument('--dup_hamming', type=int, default=2)
    ap.add_argument('--seed', type=int, default=2981)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'masks', '0'), exist_ok=True)
    rows, report = [], {'no_mask': [], 'empty': [], 'multi_mask': 0}
    load_busi(a.busi_root, a.out, a.skip_empty, rows, report)
    have_folds = load_busbra(a.busbra_root, a.out, a.skip_empty, rows, report, a.val_fold)
    df = pd.DataFrame(rows)
    if 'fold' not in df.columns:
        df['fold'] = -1
    df = make_splits(df, a.out, a.seed, a.val_fold, a.dup_hamming, have_folds)
    df.to_csv(os.path.join(a.out, 'splits.csv'), index=False)

    print('\nskipped (no mask file):', len(report['no_mask']), report['no_mask'][:10])
    print('skipped (blank mask, --skip_empty):', len(report['empty']))
    print('BUSI images with several masks merged:', report['multi_mask'])
    print('\n', df.groupby(['source', 'split']).size().unstack(fill_value=0))
    print('\n', df.groupby(['source', 'split', 'has_lesion']).size().unstack(fill_value=0))


if __name__ == '__main__':
    main()
