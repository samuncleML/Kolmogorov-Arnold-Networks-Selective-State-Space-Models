"""
Training script for KMP-UNet on the BUSI (breast ultrasound) dataset.

Reuses the same data pipeline as the KM-UNet repo this is based on:
  data/<dataset>/images/*.png
  data/<dataset>/masks/0/*.png

If you already have the KM_Unet repo's prepared BUSI folder
(KM_Unet/data/busi/{images,masks/0}), just point --data_dir at KM_Unet/data
(or copy that folder next to this script) and run with --dataset busi.

Implementation details follow the paper:
  - Input resize: 256x256
  - Augmentation: random flip + rotation
  - Loss: BCE + Dice (BCEDiceLoss)
  - Optimizer: AdamW, initial lr 1e-3
  - Scheduler: Cosine annealing
  - Batch size: 32 (default here; lower it if you run out of memory)
  - Epochs: 400
  - Train/val/test split: 70/10/20 (this script does train/val; carve out a
    held-out test split yourself if you need one, e.g. via --test_size)
"""

import argparse
import os
import random
from collections import OrderedDict
from glob import glob

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.model_selection import train_test_split
from torch.optim import lr_scheduler
from tqdm import tqdm

import archs
import losses
from dataset import Dataset
from metrics import iou_score, indicators
from utils import AverageMeter, str2bool

ARCH_NAMES = archs.__all__
LOSS_NAMES = losses.__all__
LOSS_NAMES.append('BCEWithLogitsLoss')


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default=None, help='experiment name')
    parser.add_argument('--epochs', default=400, type=int)
    parser.add_argument('-b', '--batch_size', default=32, type=int)
    parser.add_argument('--dataseed', default=2981, type=int)

    # model
    parser.add_argument('--arch', '-a', default='KMPUNet', choices=ARCH_NAMES)
    parser.add_argument('--input_channels', default=3, type=int)
    parser.add_argument('--num_classes', default=1, type=int)
    parser.add_argument('--input_w', default=256, type=int)
    parser.add_argument('--input_h', default=256, type=int)
    parser.add_argument('--base_channels', default=8, type=int,
                         help='stem width; scales the whole network (paper ~1M params)')
    parser.add_argument('--groups', default=4, type=int, help='PCMB group count')
    parser.add_argument('--d_state', default=8, type=int, help='SSM state size')
    parser.add_argument('--deep_supervision', default=False, type=str2bool)

    # loss
    parser.add_argument('--loss', default='BCEDiceLoss', choices=LOSS_NAMES)

    # dataset
    parser.add_argument('--dataset', default='busi', help='dataset name')
    parser.add_argument('--data_dir', default='data', help='dataset root dir')
    parser.add_argument('--img_ext', default='.png')
    parser.add_argument('--mask_ext', default='.png')
    parser.add_argument('--test_size', default=0.2, type=float,
                         help='fraction held out for validation')
    parser.add_argument('--output_dir', default='outputs', help='output dir')

    # optimizer / scheduler (paper: AdamW, lr 1e-3, cosine annealing)
    parser.add_argument('--optimizer', default='AdamW', choices=['AdamW', 'Adam', 'SGD'])
    parser.add_argument('--lr', '--learning_rate', default=1e-3, type=float)
    parser.add_argument('--momentum', default=0.9, type=float)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--nesterov', default=False, type=str2bool)

    parser.add_argument('--kan_lr', default=1e-2, type=float,
                         help='higher lr for KANLinear spline params')
    parser.add_argument('--kan_weight_decay', default=1e-4, type=float)

    parser.add_argument('--scheduler', default='CosineAnnealingLR',
                         choices=['CosineAnnealingLR', 'ReduceLROnPlateau', 'ConstantLR'])
    parser.add_argument('--min_lr', default=1e-5, type=float)
    parser.add_argument('--factor', default=0.1, type=float)
    parser.add_argument('--patience', default=5, type=int)
    parser.add_argument('--early_stopping', default=-1, type=int)
    parser.add_argument('--num_workers', default=4, type=int)

    return parser.parse_args()


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True


def train_one_epoch(config, loader, model, criterion, optimizer, device):
    avg = {'loss': AverageMeter(), 'iou': AverageMeter()}
    model.train()
    pbar = tqdm(total=len(loader))
    for input_, target, _ in loader:
        input_ = input_.to(device)
        target = target.to(device)

        output = model(input_)
        loss = criterion(output, target)
        iou, dice, _ = iou_score(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        avg['loss'].update(loss.item(), input_.size(0))
        avg['iou'].update(iou, input_.size(0))
        pbar.set_postfix(OrderedDict([('loss', avg['loss'].avg), ('iou', avg['iou'].avg)]))
        pbar.update(1)
    pbar.close()
    return OrderedDict([('loss', avg['loss'].avg), ('iou', avg['iou'].avg)])


def validate(config, loader, model, criterion, device):
    avg = {'loss': AverageMeter(), 'iou': AverageMeter(), 'dice': AverageMeter()}
    model.eval()
    with torch.no_grad():
        pbar = tqdm(total=len(loader))
        for input_, target, _ in loader:
            input_ = input_.to(device)
            target = target.to(device)

            output = model(input_)
            loss = criterion(output, target)
            iou, dice, _ = iou_score(output, target)

            avg['loss'].update(loss.item(), input_.size(0))
            avg['iou'].update(iou, input_.size(0))
            avg['dice'].update(dice, input_.size(0))
            pbar.set_postfix(OrderedDict(
                [('loss', avg['loss'].avg), ('iou', avg['iou'].avg), ('dice', avg['dice'].avg)]))
            pbar.update(1)
        pbar.close()
    return OrderedDict([('loss', avg['loss'].avg), ('iou', avg['iou'].avg), ('dice', avg['dice'].avg)])


def main():
    args = parse_args()
    config = vars(args)
    seed_torch(config['dataseed'])

    if config['name'] is None:
        config['name'] = f"{config['dataset']}_{config['arch']}"

    output_dir = config['output_dir']
    exp_name = config['name']
    os.makedirs(f'{output_dir}/{exp_name}', exist_ok=True)

    print('-' * 20)
    for k, v in config.items():
        print(f'{k}: {v}')
    print('-' * 20)

    with open(f'{output_dir}/{exp_name}/config.yml', 'w') as f:
        yaml.dump(config, f)

    cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    # loss
    if config['loss'] == 'BCEWithLogitsLoss':
        criterion = nn.BCEWithLogitsLoss().to(device)
    else:
        criterion = losses.__dict__[config['loss']]().to(device)

    # model
    model = archs.__dict__[config['arch']](
        num_classes=config['num_classes'],
        input_channels=config['input_channels'],
        deep_supervision=config['deep_supervision'],
        base_channels=config['base_channels'],
        groups=config['groups'],
        d_state=config['d_state'],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable params: {n_params/1e6:.4f} M')

    # param groups: higher lr for KAN spline params (as in the paper's UKAN-style training)
    param_groups = []
    for name, param in model.named_parameters():
        if 'kan' in name.lower() and ('spline' in name.lower() or 'base_weight' in name.lower()):
            param_groups.append({'params': param, 'lr': config['kan_lr'],
                                  'weight_decay': config['kan_weight_decay']})
        else:
            param_groups.append({'params': param, 'lr': config['lr'],
                                  'weight_decay': config['weight_decay']})

    if config['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(param_groups)
    elif config['optimizer'] == 'Adam':
        optimizer = optim.Adam(param_groups)
    elif config['optimizer'] == 'SGD':
        optimizer = optim.SGD(param_groups, lr=config['lr'], momentum=config['momentum'],
                               nesterov=config['nesterov'], weight_decay=config['weight_decay'])
    else:
        raise NotImplementedError

    if config['scheduler'] == 'CosineAnnealingLR':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=config['min_lr'])
    elif config['scheduler'] == 'ReduceLROnPlateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=config['factor'],
                                                    patience=config['patience'], min_lr=config['min_lr'])
    else:
        scheduler = None

    # data
    img_dir = os.path.join(config['data_dir'], config['dataset'], 'images')
    mask_dir = os.path.join(config['data_dir'], config['dataset'], 'masks')

    img_ids = sorted(glob(os.path.join(img_dir, '*' + config['img_ext'])))
    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]
    print(f'Loaded {len(img_ids)} images from {img_dir}')
    assert len(img_ids) > 0, f'No images found in {img_dir}. Check --data_dir / --dataset.'

    train_ids, val_ids = train_test_split(img_ids, test_size=config['test_size'],
                                           random_state=config['dataseed'])

    train_transform = A.Compose([
        A.RandomRotate90(),
        A.HorizontalFlip(),
        A.Resize(config['input_h'], config['input_w']),
        A.Normalize(),
    ])
    val_transform = A.Compose([
        A.Resize(config['input_h'], config['input_w']),
        A.Normalize(),
    ])

    train_dataset = Dataset(train_ids, img_dir, mask_dir, config['img_ext'], config['mask_ext'],
                             config['num_classes'], transform=train_transform)
    val_dataset = Dataset(val_ids, img_dir, mask_dir, config['img_ext'], config['mask_ext'],
                           config['num_classes'], transform=val_transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config['batch_size'],
                                                shuffle=True, num_workers=config['num_workers'],
                                                drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=config['batch_size'],
                                              shuffle=False, num_workers=config['num_workers'],
                                              drop_last=False)

    log = OrderedDict([('epoch', []), ('lr', []), ('loss', []), ('iou', []),
                        ('val_loss', []), ('val_iou', []), ('val_dice', [])])

    best_iou, best_dice, trigger = 0, 0, 0
    for epoch in range(config['epochs']):
        print(f"Epoch [{epoch}/{config['epochs']}]")
        train_log = train_one_epoch(config, train_loader, model, criterion, optimizer, device)
        val_log = validate(config, val_loader, model, criterion, device)

        if config['scheduler'] == 'CosineAnnealingLR':
            scheduler.step()
        elif config['scheduler'] == 'ReduceLROnPlateau':
            scheduler.step(val_log['loss'])

        print('loss %.4f - iou %.4f - val_loss %.4f - val_iou %.4f - val_dice %.4f' %
              (train_log['loss'], train_log['iou'], val_log['loss'], val_log['iou'], val_log['dice']))

        log['epoch'].append(epoch)
        log['lr'].append([g['lr'] for g in optimizer.param_groups][0])
        log['loss'].append(train_log['loss'])
        log['iou'].append(train_log['iou'])
        log['val_loss'].append(val_log['loss'])
        log['val_iou'].append(val_log['iou'])
        log['val_dice'].append(val_log['dice'])
        pd.DataFrame(log).to_csv(f'{output_dir}/{exp_name}/log.csv', index=False)

        trigger += 1
        if val_log['iou'] > best_iou:
            torch.save(model.state_dict(), f'{output_dir}/{exp_name}/model.pth')
            best_iou, best_dice = val_log['iou'], val_log['dice']
            print(f'=> saved best model (IoU {best_iou:.4f}, Dice {best_dice:.4f})')
            trigger = 0

        if config['early_stopping'] >= 0 and trigger >= config['early_stopping']:
            print('=> early stopping')
            break

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
