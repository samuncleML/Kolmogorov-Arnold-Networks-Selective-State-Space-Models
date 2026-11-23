import os
from collections import Counter, namedtuple
from glob import glob

import cv2
import numpy as np
import torch
import torch.utils.data


class Dataset(torch.utils.data.Dataset):
    def __init__(self, img_ids, img_dir, mask_dir, img_ext, mask_ext, num_classes, transform=None):
        """
        Args:
            img_ids (list): Image ids.
            img_dir: Image file directory.
            mask_dir: Mask file directory.
            img_ext (str): Image file extension.
            mask_ext (str): Mask file extension.
            num_classes (int): Number of classes.
            transform (Compose, optional): Compose transforms of albumentations. Defaults to None.
        
        Note:
            Make sure to put the files as the following structure:
            <dataset name>
            ├── images
            |   ├── 0a7e06.jpg
            │   ├── 0aab0a.jpg
            │   ├── 0b1761.jpg
            │   ├── ...
            |
            └── masks
                ├── 0
                |   ├── 0a7e06.png
                |   ├── 0aab0a.png
                |   ├── 0b1761.png
                |   ├── ...
                |
                ├── 1
                |   ├── 0a7e06.png
                |   ├── 0aab0a.png
                |   ├── 0b1761.png
                |   ├── ...
                ...
        """
        self.img_ids = img_ids
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        # 读取图像
        img = cv2.imread(os.path.join(self.img_dir, img_id + self.img_ext))

        # 读取掩码
        mask = []
        for i in range(self.num_classes):
            mask.append(cv2.imread(os.path.join(self.mask_dir, str(i),
                        img_id + self.mask_ext), cv2.IMREAD_GRAYSCALE)[..., None])
        mask = np.dstack(mask)

        # 如果使用了数据增强，则应用变换
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        # 归一化图像
        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1)  # 将 HWC 转为 CHW

        # 归一化掩码
        mask = mask.astype('float32') / 255
        mask = mask.transpose(2, 0, 1)  # 将 HWC 转为 CHW

        # 将掩码中的值转为 0 和 1
        if mask.max() < 1:
            mask[mask > 0] = 1.0

        # 显式指定数据类型
        img = torch.tensor(img, dtype=torch.float32)  # 转换为张量并指定数据类型
        mask = torch.tensor(mask, dtype=torch.float32)  # 转换为张量并指定数据类型

        return img, mask, {'img_id': img_id}


# =========================================================================== #
# Merged BUSI + BUS-BRA dataset
# =========================================================================== #
# One record per image. `mask_paths` has one path per class.
Sample = namedtuple('Sample', ['img_id', 'img_path', 'mask_paths', 'source'])

BUSI_PREFIXES = ('benign', 'malignant', 'normal')   # e.g. "benign (1).png"
BUSBRA_PREFIXES = ('bus_',)                         # e.g. "bus_0001-l.png"


def infer_source(img_id):
    """Guess which original dataset an image came from, from its file name.

    BUSI   : benign (N) / malignant (N) / normal (N)
    BUS-BRA: bus_XXXX-l / bus_XXXX-r
    If your merged files were renamed (e.g. prefixed with 'busi_'), pass your
    own `source_fn` to `build_merged_samples` instead.
    """
    low = img_id.lower()
    if low.startswith(BUSI_PREFIXES):
        return 'busi'
    if low.startswith(BUSBRA_PREFIXES):
        return 'bus_bra'
    return 'unknown'


def _find_mask(mask_dir, img_id, mask_ext):
    """Locate the mask for `img_id`. Tries the common naming schemes:
         <id>.png            (what prepare_busi_data.py produces)
         mask_<id>.png / <id>_mask.png
         mask_<id minus 'bus_'>.png   (original BUS-BRA: bus_0001-l -> mask_0001-l)
    """
    candidates = [img_id, 'mask_' + img_id, img_id + '_mask']
    if img_id.lower().startswith('bus_'):
        candidates.append('mask_' + img_id[4:])
    for c in candidates:
        p = os.path.join(mask_dir, c + mask_ext)
        if os.path.isfile(p):
            return p
    return None


def build_merged_samples(data_dir, datasets, img_ext='.png', mask_ext='.png',
                         num_classes=1, source_fn=infer_source):
    """Scan one or more dataset folders and return a list of `Sample`s.

    Each folder must look like  <data_dir>/<name>/images/*.png
                                <data_dir>/<name>/masks/<class_idx>/*.png

    * One folder (your merged BUSI + BUS-BRA folder): the source of every image is
      inferred from its file name with `source_fn`.
    * Several folders (BUSI and BUS-BRA still separate): the folder name is used as
      the source, and ids are prefixed with it so identical file names can't collide.

    Images without a matching mask are skipped (and reported), not silently kept.
    """
    if isinstance(datasets, str):
        datasets = [datasets]
    multi = len(datasets) > 1

    samples, skipped = [], []
    for name in datasets:
        img_dir = os.path.join(data_dir, name, 'images')
        mask_root = os.path.join(data_dir, name, 'masks')
        paths = sorted(glob(os.path.join(img_dir, '*' + img_ext)))
        if not paths:
            raise FileNotFoundError(f'No *{img_ext} images found in {img_dir}')

        for p in paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            mask_paths = [_find_mask(os.path.join(mask_root, str(c)), stem, mask_ext)
                          for c in range(num_classes)]
            if any(m is None for m in mask_paths):
                skipped.append(f'{name}/{stem}')
                continue
            samples.append(Sample(
                img_id=f'{name}/{stem}' if multi else stem,
                img_path=p,
                mask_paths=mask_paths,
                source=name if multi else source_fn(stem),
            ))

    counts = Counter(s.source for s in samples)
    print(f'Merged dataset: {len(samples)} image/mask pairs  ' +
          '  '.join(f'{k}={v}' for k, v in sorted(counts.items())))
    if skipped:
        print(f'WARNING: {len(skipped)} images had no matching mask and were skipped, '
              f'e.g. {skipped[:3]}')
    if not samples:
        raise RuntimeError('No image/mask pairs found - check --data_dir / --dataset / mask naming.')
    return samples


class MergedBUSDataset(torch.utils.data.Dataset):
    """Dataset over a list of `Sample`s (see `build_merged_samples`).

    Pre-processing is identical to `Dataset` above (same albumentations call,
    same /255 scaling, same mask binarisation), so results stay comparable with
    BUSI-only runs. Differences: it carries a `source` tag per image and does not
    require image and mask names to match.

    `transform` is a plain attribute and may be replaced between epochs - this is
    how progressive resizing swaps the Resize size (see train.py).

    Returns (img, mask, {'img_id': str, 'source': str}).
    """

    def __init__(self, samples, num_classes=1, transform=None):
        self.samples = list(samples)
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _read(path, flags):
        arr = cv2.imread(path, flags)
        if arr is None:
            raise IOError(f'Could not read image file: {path}')
        return arr

    def __getitem__(self, idx):
        s = self.samples[idx]

        # IMREAD_COLOR guarantees 3 channels even for grayscale ultrasound PNGs
        img = self._read(s.img_path, cv2.IMREAD_COLOR)
        mask = np.dstack([self._read(m, cv2.IMREAD_GRAYSCALE)[..., None] for m in s.mask_paths])

        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented['image'], augmented['mask']

        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1)

        mask = mask.astype('float32') / 255
        mask = mask.transpose(2, 0, 1)
        if mask.max() < 1:          # handles 0/1-valued masks as well as 0/255
            mask[mask > 0] = 1.0

        return (torch.tensor(img, dtype=torch.float32),
                torch.tensor(mask, dtype=torch.float32),
                {'img_id': s.img_id, 'source': s.source})
