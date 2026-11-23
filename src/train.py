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

Additions on top of the paper's protocol:
  - Merged datasets: --dataset accepts one merged folder (e.g. busi_busbra) or
    several folders (e.g. busi bus_bra); see dataset.MergedBUSDataset.
  - Progressive resizing (--prog_resize): train at small resolutions first and finish
    at --input_h/--input_w. Validation is always done at the final resolution.
  - Automatic mixed precision (--amp): fp16 (+GradScaler) or bf16 autocast on CUDA.
    The KAN spline layers and the Mamba selective scan stay in fp32 (see kan.py/archs.py).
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
from dataset import MergedBUSDataset, build_merged_samples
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
    parser.add_argument('--dataset', default=['busi'], nargs='+',
                         help='dataset folder name(s) under --data_dir. One merged folder, '
                              'or several folders to be concatenated (e.g. busi bus_bra)')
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

    # automatic mixed precision
    parser.add_argument('--amp', default=True, type=str2bool,
                         help='mixed precision (CUDA only; silently off on CPU)')
    parser.add_argument('--amp_dtype', default='fp16', choices=['fp16', 'bf16'],
                         help='fp16 uses GradScaler; bf16 needs an Ampere-or-newer GPU')

    # progressive resizing
    parser.add_argument('--prog_resize', default=True, type=str2bool,
                         help='train at increasing resolutions, ending at input_h x input_w')
    parser.add_argument('--prog_sizes', default=None, nargs='+', type=int,
                         help='square side length per stage, last must equal --input_h. '
                              'Each must be a multiple of 32. Default: ~1/2, 3/4, 1x of input size '
                              '(128 192 256 for 256)')
    parser.add_argument('--prog_fractions', default=None, nargs='+', type=float,
                         help='fraction of --epochs spent in each stage (must sum to 1). '
                              'Default: last stage gets 40%%, the rest is split equally')

    return parser.parse_args()


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True


def make_train_transform(size):
    return A.Compose([
        A.RandomRotate90(),
        A.HorizontalFlip(),
        A.Resize(size, size),
        A.Normalize(),
    ])


def make_train_transform_hw(config):
    """Original (fixed-size) training transform, used when --prog_resize is off."""
    return A.Compose([
        A.RandomRotate90(),
        A.HorizontalFlip(),
        A.Resize(config['input_h'], config['input_w']),
        A.Normalize(),
    ])


def make_val_transform(h, w):
    return A.Compose([A.Resize(h, w), A.Normalize()])


def build_resize_schedule(epochs, final_size, sizes=None, fractions=None):
    """Return a list with the training resolution for every epoch."""
    if sizes is None:
        raw = [final_size * 0.5, final_size * 0.75, final_size]
        sizes = []
        for r in raw:
            v = max(32, int(round(r / 32)) * 32)   # the network needs multiples of 32
            if v not in sizes:
                sizes.append(v)
        sizes[-1] = final_size
    assert all(sz % 32 == 0 for sz in sizes), f'--prog_sizes must be multiples of 32, got {sizes}'
    assert sizes[-1] == final_size, f'last --prog_sizes entry ({sizes[-1]}) must equal --input_h ({final_size})'
    assert sizes == sorted(sizes), f'--prog_sizes should be increasing, got {sizes}'

    if fractions is None:
        n = len(sizes)
        fractions = [1.0] if n == 1 else [0.6 / (n - 1)] * (n - 1) + [0.4]
    assert len(fractions) == len(sizes), '--prog_fractions needs one value per --prog_sizes entry'
    assert abs(sum(fractions) - 1.0) < 1e-6, f'--prog_fractions must sum to 1, got {sum(fractions)}'

    bounds = np.cumsum(fractions) * epochs
    schedule = []
    for e in range(epochs):
        idx = int(np.searchsorted(bounds, e, side='right'))
        schedule.append(sizes[min(idx, len(sizes) - 1)])
    schedule[-1] = sizes[-1]   # the last epoch always runs at the final resolution
    return schedule


def make_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)       # torch >= 2.3
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)          # torch 2.0 - 2.2


def train_one_epoch(config, loader, model, criterion, optimizer, device, amp, scaler):
    avg = {'loss': AverageMeter(), 'iou': AverageMeter()}
    model.train()
    pbar = tqdm(total=len(loader))
    for input_, target, _ in loader:
        input_ = input_.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp['dtype'], enabled=amp['enabled']):
            output = model(input_)
        # loss in fp32: Dice sums over H*W elements, which can overflow fp16
        output = output.float()
        loss = criterion(output, target)

        # no-ops when the scaler is disabled (fp32 or bf16)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        iou, dice, _ = iou_score(output.detach(), target)

        avg['loss'].update(loss.item(), input_.size(0))
        avg['iou'].update(iou, input_.size(0))
        pbar.set_postfix(OrderedDict([('loss', avg['loss'].avg), ('iou', avg['iou'].avg)]))
        pbar.update(1)
    pbar.close()
    return OrderedDict([('loss', avg['loss'].avg), ('iou', avg['iou'].avg)])


def validate(config, loader, model, criterion, device, amp):
    avg = {'loss': AverageMeter(), 'iou': AverageMeter(), 'dice': AverageMeter()}
    model.eval()
    with torch.no_grad():
        pbar = tqdm(total=len(loader))
        for input_, target, _ in loader:
            input_ = input_.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp['dtype'], enabled=amp['enabled']):
                output = model(input_)
            output = output.float()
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
        config['name'] = f"{'+'.join(config['dataset'])}_{config['arch']}"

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

    # automatic mixed precision
    amp_enabled = bool(config['amp']) and device.type == 'cuda'
    amp_dtype = torch.float16 if config['amp_dtype'] == 'fp16' else torch.bfloat16
    if amp_enabled and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print('bf16 is not supported on this GPU -> falling back to fp16')
        amp_dtype = torch.float16
    if config['amp'] and not amp_enabled:
        print('AMP requested but no CUDA device found -> running in fp32')
    # GradScaler is only needed for fp16 (bf16 has fp32's exponent range)
    scaler = make_grad_scaler(enabled=amp_enabled and amp_dtype == torch.float16)
    amp = {'enabled': amp_enabled, 'dtype': amp_dtype}
    print(f"AMP: {'on (' + str(amp_dtype).split('.')[-1] + ')' if amp_enabled else 'off'}")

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
    samples = build_merged_samples(config['data_dir'], config['dataset'],
                                    img_ext=config['img_ext'], mask_ext=config['mask_ext'],
                                    num_classes=config['num_classes'])

    # stratify by source so train and val both contain BUSI and BUS-BRA in the same proportions
    sources = [smp.source for smp in samples]
    source_counts = {k: sources.count(k) for k in set(sources)}
    stratify = sources if len(source_counts) > 1 and min(source_counts.values()) >= 2 else None
    train_samples, val_samples = train_test_split(samples, test_size=config['test_size'],
                                                   random_state=config['dataseed'],
                                                   stratify=stratify)
    print(f'Train: {len(train_samples)}  Val: {len(val_samples)}')

    # progressive resizing schedule: one training resolution per epoch
    if config['prog_resize']:
        assert config['input_h'] == config['input_w'], 'progressive resizing assumes square input'
        schedule = build_resize_schedule(config['epochs'], config['input_h'],
                                          config['prog_sizes'], config['prog_fractions'])
        print('Progressive resizing schedule (epochs per size):',
              {sz: schedule.count(sz) for sz in sorted(set(schedule))})
    else:
        schedule = [None] * config['epochs']

    first_size = schedule[0] or config['input_h']
    train_dataset = MergedBUSDataset(train_samples, config['num_classes'],
                                      transform=make_train_transform(first_size)
                                      if config['prog_resize'] else make_train_transform_hw(config))
    # validation always runs at the final resolution so val_iou is comparable across epochs
    val_dataset = MergedBUSDataset(val_samples, config['num_classes'],
                                    transform=make_val_transform(config['input_h'], config['input_w']))

    # persistent_workers must stay False: workers are re-created every epoch, which is what
    # lets a changed train_dataset.transform (new resize) reach them.
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config['batch_size'],
                                                shuffle=True, num_workers=config['num_workers'],
                                                drop_last=True, persistent_workers=False,
                                                pin_memory=device.type == 'cuda')
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=config['batch_size'],
                                              shuffle=False, num_workers=config['num_workers'],
                                              drop_last=False, persistent_workers=False,
                                              pin_memory=device.type == 'cuda')

    log = OrderedDict([('epoch', []), ('lr', []), ('train_size', []), ('loss', []), ('iou', []),
                        ('val_loss', []), ('val_iou', []), ('val_dice', [])])

    best_iou, best_dice, trigger = 0, 0, 0
    current_size = first_size
    for epoch in range(config['epochs']):
        size = schedule[epoch] or config['input_h']
        if config['prog_resize'] and size != current_size:
            train_dataset.transform = make_train_transform(size)
            current_size = size
            print(f'=> progressive resizing: training at {size}x{size} from epoch {epoch}')
        print(f"Epoch [{epoch}/{config['epochs']}] (train size {current_size})")
        train_log = train_one_epoch(config, train_loader, model, criterion, optimizer, device,
                                     amp, scaler)
        val_log = validate(config, val_loader, model, criterion, device, amp)

        if config['scheduler'] == 'CosineAnnealingLR':
            scheduler.step()
        elif config['scheduler'] == 'ReduceLROnPlateau':
            scheduler.step(val_log['loss'])

        print('loss %.4f - iou %.4f - val_loss %.4f - val_iou %.4f - val_dice %.4f' %
              (train_log['loss'], train_log['iou'], val_log['loss'], val_log['iou'], val_log['dice']))

        log['epoch'].append(epoch)
        log['lr'].append([g['lr'] for g in optimizer.param_groups][0])
        log['train_size'].append(current_size)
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
