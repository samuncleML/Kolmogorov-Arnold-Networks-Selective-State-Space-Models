"""Stage 1: train the U-Net++ teacher (pretrained encoder) on the SAME train split the student uses.

    pip install segmentation-models-pytorch
    # one GPU
    python train_teacher.py --dataset busi_busbra --data_dir data --epochs 50 --amp
    # all GPUs on the machine (e.g. Kaggle T4 x2); --batch_size is PER GPU
    torchrun --standalone --nproc_per_node=2 train_teacher.py --dataset busi_busbra --data_dir data --epochs 50 --amp
"""
import argparse
import csv
import os
import time

import torch
from torch.cuda.amp import GradScaler, autocast

from kd_common import (build_loaders, build_teacher, load_norm, dist_cleanup, dist_setup, evaluate, load_weights, read_ckpt, reduce_sum,
                       resolve_resume, restore_training_state, save_last, seed_all, seg_loss, unwrap, warmup_cosine,
                       wrap_ddp)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='busi_busbra')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--output_dir', default='outputs')
    p.add_argument('--name', default='teacher_unetpp_resnet34')
    p.add_argument('--arch', default='UnetPlusPlus', help='smp architecture: Unet, UnetPlusPlus, MAnet, FPN, DeepLabV3Plus, UPerNet, ...')
    p.add_argument('--encoder', default='resnet34', help='e.g. resnet34, resnet50, efficientnet-b4, tu-convnext_small')
    p.add_argument('--norm', default='imagenet', choices=['imagenet', 'dataset'], help="input mean/std: ImageNet defaults or the training-set statistics (norm_stats.json)")
    p.add_argument('--encoder_weights', default='imagenet')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=8, help='per GPU')
    p.add_argument('--input_size', type=int, default=256)     # must be divisible by 32
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--dataseed', type=int, default=2981)      # same default as train.py
    p.add_argument('--seed', type=int, default=1029)
    p.add_argument('--aug', default='repo', choices=['repo', 'ultrasound'])
    p.add_argument('--skip_empty_masks', action='store_true', help='drop images whose mask is blank (normal cases)')
    p.add_argument('--num_workers', type=int, default=2, help='per GPU process')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--log_every', type=int, default=20, help='print progress every N iterations (0 = off)')
    p.add_argument('--resume', default='', help="'' = fresh run | 'auto' = <output_dir>/<name>/last.pth if present | path to last.pth / *_best.pth / raw state_dict")
    p.add_argument('--resume_epoch', type=int, default=None, help='weights-only checkpoints: epochs already done (sets the LR schedule position)')
    p.add_argument('--no_find_unused', action='store_true', help='DDP: faster, but errors if some parameters get no gradient')
    return p.parse_args()


def main():
    args = parse()
    rank, world, local, device = dist_setup()
    seed_all(args.seed + rank)
    main_proc = rank == 0
    out = os.path.join(args.output_dir, args.name)
    os.makedirs(out, exist_ok=True)

    train_loader, val_loader = build_loaders(args, rank=rank, world=world)
    norm = load_norm(args)
    model = build_teacher(args.arch, args.encoder, args.encoder_weights).to(device)
    if main_proc:
        print(f'teacher {args.arch} / {args.encoder}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters | input norm: {args.norm} {norm}')
    resume_path = resolve_resume(args.resume, out)
    ck = None
    if resume_path:
        ck = read_ckpt(resume_path)
        load_weights(model, ck)                     # before DDP wrapping
    elif args.resume == 'auto' and main_proc:
        print('--resume auto: no last.pth found, starting fresh')
    model = wrap_ddp(model, local, world, find_unused=not args.no_find_unused)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = warmup_cosine(opt, args.warmup, args.epochs)
    scaler = GradScaler(enabled=args.amp)

    best, start_epoch, log_path = -1.0, 0, os.path.join(out, 'log.csv')
    if ck is not None:
        start_epoch, best, mode = restore_training_state(ck, opt, sched, scaler, args.resume_epoch)
        if main_proc:
            print(f'resumed ({mode}) from {resume_path}: continuing at epoch {start_epoch + 1}/{args.epochs}, best val IoU so far {best:.4f}')
    if ck is not None and mode == 'weights-only':
        m0 = evaluate(unwrap(model), val_loader, device, world=world)     # all processes take part
        if main_proc:
            print(f'loaded teacher weights measured on the validation split: IoU {m0["iou"]:.4f} Dice {m0["dice"]:.4f} '
                  f'FP(normal) {m0["fp_rate_normal"]:.3f} (checkpoint metadata said IoU {best:.4f}); using the measured IoU as "best so far"')
        best = m0['iou']
    if main_proc and not (ck is not None and os.path.exists(log_path)):
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'val_iou', 'val_dice', 'val_iou_pooled', 'val_fp_rate_normal'])
    if start_epoch >= args.epochs:
        if main_proc:
            print(f'nothing to do: checkpoint is already at epoch {start_epoch} >= --epochs {args.epochs}')
        dist_cleanup()
        return

    for epoch in range(start_epoch, args.epochs):
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for it, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(enabled=args.amp):
                loss = seg_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += loss.item() * x.size(0)
            n += x.size(0)
            if main_proc and args.log_every and (it + 1) % args.log_every == 0:
                print(f'  epoch {epoch + 1} iter {it + 1}/{len(train_loader)} loss {loss.item():.4f} | '
                      f'{(time.time() - t0) / (it + 1):.1f} s/iter', flush=True)
        sched.step()
        run, n = reduce_sum([run, n], device, world)

        m = evaluate(unwrap(model), val_loader, device, world=world)     # all processes take part
        if main_proc:
            print(f'epoch {epoch + 1}/{args.epochs} loss {run / n:.4f} | val IoU {m["iou"]:.4f} Dice {m["dice"]:.4f} '
                  f'pooled {m["iou_pooled"]:.4f} FP(normal) {m["fp_rate_normal"]:.3f} | {time.time() - t0:.0f}s', flush=True)
            with open(log_path, 'a', newline='') as f:
                csv.writer(f).writerow([epoch + 1, run / n, m['iou'], m['dice'], m['iou_pooled'], m['fp_rate_normal']])
            if m['iou'] > best:
                best = m['iou']
                torch.save({'model': unwrap(model).state_dict(), 'arch': args.arch, 'encoder': args.encoder, 'norm': norm,
                            'val': m, 'epoch': epoch + 1},
                           os.path.join(out, 'teacher_best.pth'))
            save_last(os.path.join(out, 'last.pth'), model, opt, sched, scaler, epoch + 1, best, args, norm=norm)
    if main_proc:
        print(f'best teacher val IoU (per-image, lesion images): {best:.4f}')
    dist_cleanup()


if __name__ == '__main__':
    main()
