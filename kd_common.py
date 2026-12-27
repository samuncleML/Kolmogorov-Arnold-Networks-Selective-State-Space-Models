"""Shared helpers for the U-Net++ -> KMPUNet distillation pipeline.

Place this file (and train_teacher.py / distill_student.py) next to train.py inside KM_Unet/.
It reuses src/dataset.py and src/archs.py and does NOT modify them.
"""
import json
import math
import os
import random
from glob import glob

os.environ.setdefault('ALBUMENTATIONS_DISABLE_VERSION_CHECK', '1')

import albumentations as A
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, Subset
from sklearn.model_selection import train_test_split

from src.dataset import Dataset


def seed_all(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


# ----------------------------------------------------------------------------- multi-GPU (DDP) helpers
def dist_setup():
    """Initialise DistributedDataParallel when launched with torchrun (WORLD_SIZE > 1).
    Returns (rank, world_size, local_rank, device). Without torchrun it falls back to one process / one device."""
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world > 1:
        rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            dist.init_process_group('nccl')
            return rank, world, local, torch.device('cuda', local)
        dist.init_process_group('gloo')
        return rank, world, local, torch.device('cpu')
    return 0, 1, 0, torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def dist_cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def wrap_ddp(model, local, world, find_unused=False, sync_bn=True):
    """SyncBatchNorm (GPU only) + DistributedDataParallel; no-op for a single process."""
    if world <= 1:
        return model
    cuda = next(model.parameters()).is_cuda
    if sync_bn and cuda:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return DDP(model, device_ids=[local] if cuda else None, find_unused_parameters=find_unused)


def unwrap(model):
    return model.module if isinstance(model, DDP) else model


def reduce_sum(vals, device, world):
    """Sum a list of numbers over all processes."""
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


# ----------------------------------------------------------------------------- normalisation / teacher helpers
IMAGENET_NORM = {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}     # = albumentations' Normalize() default


def load_norm(args):
    """Input normalisation: 'imagenet' (default, what Normalize() used so far) or 'dataset' = the per-channel mean/std
    of the training images, from <data_dir>/<dataset>/norm_stats.json (scripts/compute_norm_stats.py)."""
    if getattr(args, 'norm', 'imagenet') == 'dataset':
        p = os.path.join(args.data_dir, args.dataset, 'norm_stats.json')
        if not os.path.isfile(p):
            raise SystemExit(f'--norm dataset: {p} not found. Run: python scripts/compute_norm_stats.py --data_dir {args.data_dir} --dataset {args.dataset}')
        d = json.load(open(p))
        return {'mean': list(d['mean']), 'std': list(d['std'])}
    return {'mean': list(IMAGENET_NORM['mean']), 'std': list(IMAGENET_NORM['std'])}


def same_norm(a, b):
    return all(abs(x - y) < 1e-6 for k in ('mean', 'std') for x, y in zip(a[k], b[k]))


class Renorm(torch.nn.Module):
    """Wraps a model that expects inputs normalised with `t_norm` so it can be fed inputs normalised with `s_norm`
    (x_t = (x_s * std_s + mean_s - mean_t) / std_t)."""
    def __init__(self, model, s_norm, t_norm):
        super().__init__()
        self.model = model
        s_m, s_s = torch.tensor(s_norm['mean']).view(1, 3, 1, 1), torch.tensor(s_norm['std']).view(1, 3, 1, 1)
        t_m, t_s = torch.tensor(t_norm['mean']).view(1, 3, 1, 1), torch.tensor(t_norm['std']).view(1, 3, 1, 1)
        self.register_buffer('scale', s_s / t_s)
        self.register_buffer('shift', (s_m - t_m) / t_s)

    def forward(self, x):
        return self.model(x * self.scale + self.shift)


def build_teacher(arch='UnetPlusPlus', encoder='resnet34', weights='imagenet'):
    """Any segmentation_models_pytorch architecture (Unet, UnetPlusPlus, MAnet, FPN, DeepLabV3Plus, UPerNet, ...)
    with any encoder it supports (resnet34, resnet50, efficientnet-b4, tu-convnext_small, ...)."""
    import segmentation_models_pytorch as smp
    cls = getattr(smp, arch, None)
    if cls is None:
        raise SystemExit(f'segmentation_models_pytorch has no architecture called {arch}')
    return cls(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=1)


# ----------------------------------------------------------------------------- data
def get_splits(data_dir, dataset, dataseed, img_ext='.png'):
    """Same split as train.py: sorted ids, 80/20, random_state=dataseed.
    The teacher MUST be trained on the same train split the student uses."""
    img_dir = os.path.join(data_dir, dataset, 'images')
    mask_dir = os.path.join(data_dir, dataset, 'masks')
    splits_csv = os.path.join(data_dir, dataset, 'splits.csv')
    if os.path.isfile(splits_csv):                       # written by scripts/prepare_merged_data.py
        import pandas as pd
        df = pd.read_csv(splits_csv)
        train_ids = sorted(df.loc[df.split == 'train', 'id'].astype(str))
        val_ids = sorted(df.loc[df.split == 'val', 'id'].astype(str))
        print(f'using {splits_csv}')
        return img_dir, mask_dir, train_ids, val_ids
    ids = sorted(glob(os.path.join(img_dir, '*' + img_ext)))
    ids = [os.path.splitext(os.path.basename(p))[0] for p in ids]
    train_ids, val_ids = train_test_split(ids, test_size=0.2, random_state=dataseed)
    return img_dir, mask_dir, train_ids, val_ids


def build_transforms(size, aug='repo', norm=None):
    norm = norm or IMAGENET_NORM
    if aug == 'repo':          # identical to train.py
        train_tf = [A.RandomRotate90(), A.HorizontalFlip()]
    elif aug == 'ultrasound':  # milder geometry, plus intensity changes (probe is always at the top)
        train_tf = [
            A.HorizontalFlip(),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        ]
    else:
        raise ValueError(aug)
    nm = A.Normalize(mean=norm['mean'], std=norm['std'])
    train_t = A.Compose(train_tf + [A.Resize(size, size), nm])
    val_t = A.Compose([A.Resize(size, size), A.Normalize(mean=norm['mean'], std=norm['std'])])
    return train_t, val_t


def build_loaders(args, img_ext='.png', mask_ext='.png', rank=0, world=1):
    """--batch_size is PER GPU. With world > 1 the train set is split across processes with a DistributedSampler
    (call train_loader.sampler.set_epoch(epoch) every epoch) and the validation set is sharded by index."""
    img_dir, mask_dir, train_ids, val_ids = get_splits(args.data_dir, args.dataset, args.dataseed, img_ext)
    train_t, val_t = build_transforms(args.input_size, args.aug, load_norm(args))
    skip_empty = getattr(args, 'skip_empty_masks', False)
    mk = lambda ids, tf: Dataset(ids, img_dir, mask_dir, img_ext, mask_ext, 1, transform=tf,
                                 skip_missing_masks=True, skip_empty_masks=skip_empty)
    train_ds, val_ds = mk(train_ids, train_t), mk(val_ids, val_t)
    n_train, n_val = len(train_ds), len(val_ds)
    if world > 1:
        sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                                   num_workers=args.num_workers, drop_last=True)
        val_ds = Subset(val_ds, list(range(rank, n_val, world)))          # each process evaluates its own shard
    else:
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                                   num_workers=args.num_workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                             num_workers=args.num_workers, drop_last=False)
    if rank == 0:
        print(f'train: {n_train} images | val: {n_val} images | GPUs: {world} | batch per GPU: {args.batch_size} '
              f'(effective {args.batch_size * world})')
    return train_loader, val_loader


# ----------------------------------------------------------------------------- losses
def seg_loss(logits, target):
    """0.5*BCE (all images) + Dice (lesion images only, so empty-mask images don't add a noisy term)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    has = (target.sum((1, 2, 3)) > 0).float()
    dice = (dice * has).sum() / has.sum().clamp(min=1)
    return 0.5 * bce + dice


def kd_term(s_logits, t_logits, T=3.0):
    """Soft-label distillation for binary segmentation (teacher is frozen / no grad)."""
    t_soft = torch.sigmoid(t_logits / T)
    return F.binary_cross_entropy_with_logits(s_logits / T, t_soft) * (T * T)


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def eval_stats(model, loader, device, thr=0.5, min_fp_pixels=1, teacher=None):
    """Raw per-shard statistics (so they can be combined across GPUs). With a teacher, also the per-image IoU between
    the model's predicted mask and the teacher's (1.0 when both predict nothing) = how faithfully it imitates it."""
    model.eval()
    ious, dices, agree = [], [], []
    tot_i = tot_u = 0.0
    n_normal = n_normal_fp = 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        pred = (torch.sigmoid(out) > thr).float()
        inter = (pred * y).sum((1, 2, 3))
        ps, ts = pred.sum((1, 2, 3)), y.sum((1, 2, 3))
        union = ps + ts - inter
        has = ts > 0
        if teacher is not None:
            t_out = teacher(x)
            if isinstance(t_out, (list, tuple)):
                t_out = t_out[-1]
            t_pred = (torch.sigmoid(t_out) > thr).float()
            t_inter = (pred * t_pred).sum((1, 2, 3))
            t_union = ps + t_pred.sum((1, 2, 3)) - t_inter
            agree += torch.where(t_union > 0, t_inter / t_union.clamp(min=1.0), torch.ones_like(t_union)).tolist()
        ious += ((inter + 1e-7) / (union + 1e-7))[has].tolist()
        dices += ((2 * inter + 1e-7) / (ps + ts + 1e-7))[has].tolist()
        tot_i += inter.sum().item()
        tot_u += union.sum().item()
        n_normal += (~has).sum().item()
        n_normal_fp += ((~has) & (ps >= min_fp_pixels)).sum().item()
    return {'ious': ious, 'dices': dices, 'agree': agree, 'tot_i': tot_i, 'tot_u': tot_u, 'n_normal': n_normal, 'n_fp': n_normal_fp}


def reduce_stats(stats_list):
    ious = [v for s in stats_list for v in s['ious']]
    dices = [v for s in stats_list for v in s['dices']]
    agree = [v for s in stats_list for v in s.get('agree', [])]
    tot_i, tot_u = sum(s['tot_i'] for s in stats_list), sum(s['tot_u'] for s in stats_list)
    n_normal, n_fp = sum(s['n_normal'] for s in stats_list), sum(s['n_fp'] for s in stats_list)
    return {
        'iou': float(np.mean(ious)) if ious else 0.0,            # per-image mean, lesion images only
        'dice': float(np.mean(dices)) if dices else 0.0,
        'iou_pooled': tot_i / max(tot_u, 1.0),                   # dataset-level (closer to train.py's metric)
        'fp_rate_normal': (n_fp / n_normal) if n_normal else float('nan'),
        'agree_iou': float(np.mean(agree)) if agree else float('nan'),   # mean IoU with the teacher's masks (all images)
        'n_lesion': len(ious),
        'n_normal': n_normal,
    }


def evaluate(model, loader, device, thr=0.5, min_fp_pixels=1, world=1, teacher=None):
    """Evaluate on this process's shard and combine over all GPUs (every process must call it).
    Pass the UNWRAPPED model (unwrap(model)) so no DDP collectives run in the forward pass."""
    st = eval_stats(model, loader, device, thr, min_fp_pixels, teacher)
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, st)
        return reduce_stats(gathered)
    return reduce_stats([st])


def warmup_cosine(optimizer, warmup, total, min_ratio=0.01):
    def f(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        t = (epoch - warmup) / max(total - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def tail_lambda(start, total, min_ratio=0.01):
    """LR factor that is 1.0 at epoch `start` and decays (cosine) to min_ratio at epoch `total`."""
    def f(epoch):
        t = min(max((epoch - start) / max(total - start, 1), 0.0), 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def apply_lr_plan(opt, sched, plan, total, reset_lr):
    """Re-base the LR schedule of a resumed run. Two kinds of plan:
      mode 'global': a cosine curve that is treated as if the run had STARTED at epoch 1 with peak plan['lr']
                     (plan['warmup'] warm-up epochs, then cosine to plan['end'] at epoch `total`). On resume the LR is the
                     value of that curve at the resumed epoch.
      otherwise ('tail'): LR = plan['lr'] at epoch plan['start'], cosine-decaying to plan['end'] at epoch `total`.
    plan['end'] defaults to 1% of plan['lr']. reset_lr=True sets the optimizer's LR now (new plan); False keeps the LR
    restored from a checkpoint."""
    mn = plan.get('end', plan['lr'] * 0.01) / plan['lr']
    if plan.get('mode') == 'global':
        w = plan.get('warmup', 0)

        def f(epoch):
            if epoch < w:
                return (epoch + 1) / max(w, 1)
            t = min(max((epoch - w) / max(total - w, 1), 0.0), 1.0)
            return mn + (1 - mn) * 0.5 * (1 + math.cos(math.pi * t))
    else:
        f = tail_lambda(plan['start'], total, mn)
    n = len(opt.param_groups)
    sched.base_lrs = [plan['lr']] * n
    sched.lr_lambdas = [f] * n
    for g in opt.param_groups:
        g['initial_lr'] = plan['lr']
        if reset_lr:
            g['lr'] = plan['lr'] * f(sched.last_epoch)


# ----------------------------------------------------------------------------- checkpoints / resume
def resolve_resume(arg, out_dir):
    """'' -> None (fresh run); 'auto' -> <out_dir>/last.pth if it exists; otherwise a path that must exist."""
    if not arg:
        return None
    if arg == 'auto':
        p = os.path.join(out_dir, 'last.pth')
        return p if os.path.isfile(p) else None
    if not os.path.isfile(arg):
        raise SystemExit(f'--resume: file not found: {arg}')
    return arg


def read_ckpt(path):
    """Accepts our last.pth / *_best.pth dicts or a raw state_dict (e.g. the model.pth saved by train.py)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if not (isinstance(ck, dict) and 'model' in ck and isinstance(ck['model'], dict)):
        ck = {'model': ck}
    return ck


def normalize_keys(state_dict):
    """Drop a leading 'module.' (DataParallel / DDP) from every key."""
    return {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}


def load_weights(model, ck):
    """Load ck['model'] into model. Fails loudly on any key mismatch instead of silently loading part of it."""
    res = model.load_state_dict(normalize_keys(ck['model']), strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise SystemExit('Checkpoint does not match the model.\n'
                         f'  missing keys   ({len(res.missing_keys)}): {res.missing_keys[:5]}\n'
                         f'  unexpected keys({len(res.unexpected_keys)}): {res.unexpected_keys[:5]}\n'
                         'Check the architecture arguments (base_channels, groups, d_state, no_kan, ...) or the encoder.')


def restore_training_state(ck, opt, sched, scaler=None, resume_epoch=None):
    """Returns (start_epoch, best_val_iou, mode). Full checkpoint (last.pth): optimizer, LR schedule and AMP scaler are
    restored exactly. Weights-only checkpoint: optimizer is fresh (Adam moments restart) and the LR schedule is
    advanced to start_epoch; start_epoch = --resume_epoch, else the checkpoint's own epoch, else 0."""
    if 'optimizer' in ck:
        opt.load_state_dict(ck['optimizer'])
        if sched is not None and ck.get('scheduler'):
            sched.load_state_dict(ck['scheduler'])
        if scaler is not None and scaler.is_enabled() and ck.get('scaler'):
            scaler.load_state_dict(ck['scaler'])
        return int(ck['epoch']), float(ck.get('best', -1.0)), 'full'
    start = int(resume_epoch if resume_epoch is not None else ck.get('epoch', 0))
    for _ in range(start):                      # move the LR schedule to the right place (no optimizer step needed)
        sched.step()
    best = float((ck.get('val') or {}).get('iou', -1.0))
    return start, best, 'weights-only'


def save_last(path, model, opt, sched, scaler, epoch_done, best, args, lr_plan=None, norm=None):
    """Atomic save (write temp file, then rename) so an interrupted write cannot corrupt the checkpoint."""
    tmp = path + '.tmp'
    torch.save({'model': unwrap(model).state_dict(), 'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(),
                'scaler': scaler.state_dict() if scaler is not None else None,
                'epoch': epoch_done, 'best': best, 'args': vars(args), 'lr_plan': lr_plan, 'norm': norm}, tmp)
    os.replace(tmp, path)
