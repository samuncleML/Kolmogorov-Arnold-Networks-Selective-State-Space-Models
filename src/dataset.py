import os

import cv2
import numpy as np
import torch
import torch.utils.data


class Dataset(torch.utils.data.Dataset):
    def __init__(self, img_ids, img_dir, mask_dir, img_ext, mask_ext, num_classes, transform=None,
                 skip_missing_masks=True, skip_empty_masks=False, verbose=True):
        """
        Args:
            img_ids (list): Image ids.
            img_dir: Image file directory.
            mask_dir: Mask file directory.
            img_ext (str): Image file extension.
            mask_ext (str): Mask file extension.
            num_classes (int): Number of classes.
            transform (Compose, optional): Compose transforms of albumentations. Defaults to None.
            skip_missing_masks (bool): drop images whose mask file is missing (default True).
            skip_empty_masks (bool): also drop images whose mask is completely blank (default False).
            verbose (bool): print how many images were skipped.
        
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
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = num_classes
        self.transform = transform

        # Skip images that have no mask (and optionally images whose mask is blank).
        kept, missing, empty = [], [], []
        for img_id in img_ids:
            mask_paths = [os.path.join(mask_dir, str(i), img_id + mask_ext) for i in range(num_classes)]
            if skip_missing_masks and not all(os.path.isfile(p) for p in mask_paths):
                missing.append(img_id)
                continue
            if skip_empty_masks:
                blank = True
                for p in mask_paths:
                    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                    if m is not None and (m > 0).any():
                        blank = False
                        break
                if blank:
                    empty.append(img_id)
                    continue
            kept.append(img_id)
        if img_ids and not kept:
            ex = os.path.join(mask_dir, '0', img_ids[0] + mask_ext)
            raise RuntimeError(f'[Dataset] all {len(img_ids)} images were skipped (no mask found). Masks are expected at '
                               f'<mask_dir>/<class index>/<image id><mask_ext>, e.g. {ex}')
        if verbose and missing and len(missing) > 0.2 * len(img_ids):
            print(f'[Dataset] WARNING: {len(missing)}/{len(img_ids)} images have no mask - check the mask folder/naming. '
                  f'First expected path: {os.path.join(mask_dir, "0", missing[0] + mask_ext)}')
        if verbose and (missing or empty):
            print(f'[Dataset] kept {len(kept)}/{len(img_ids)} images | skipped {len(missing)} without a mask'
                  f'{f" and {len(empty)} with a blank mask" if skip_empty_masks else ""}')
        self.skipped_missing = missing
        self.skipped_empty = empty
        self.img_ids = kept

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        # 读取图像
        img = cv2.imread(os.path.join(self.img_dir, img_id + self.img_ext))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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
        img = img.astype('float32')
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
