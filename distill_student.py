"""Stage 2: train KMPUNet with distillation from the frozen U-Net++ teacher.

    python distill_student.py --teacher_ckpt outputs/teacher_unetpp_resnet34/teacher_best.pth \
        --epochs 300 --kd_epochs 100 --lam_start 1.0 --lam_end 0.0 --T 3

Baseline (no distillation, same script, same everything else):  --lam_start 0
The architecture is built exactly the way train.py builds it; src/archs.py is not modified.

Both GPUs (e.g. Kaggle T4 x2): replace `python distill_student.py` with
    torchrun --standalone --nproc_per_node=2 distill_student.py ...
--batch_size is PER GPU (effective batch = batch_size x number of GPUs).
"""
import argparse
import csv
import os
import time

import torch
from torch.cuda.amp import GradScaler, autocast

from src import archs
from kd_common import (Renorm, build_loaders, build_teacher, load_norm, same_norm, dist_cleanup, dist_setup, evaluate, kd_term, load_weights, read_ckpt,
                       reduce_sum, resolve_resume, restore_training_state, save_last, seed_all, seg_loss, unwrap,
                       warmup_cosine, wrap_ddp, apply_lr_plan)


def str2bool(v):
    return str(v).lower() in ('1', 'true', 'yes', 'y')


def parse():
    p = argparse.ArgumentParser()
    # data
    p.add_argument('--dataset', default='busi')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--output_dir', default='outputs')
    p.add_argument('--name', default=None)
    p.add_argument('--input_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=8, help='per GPU')
    p.add_argument('--dataseed', type=int, default=2981)
    p.add_argument('--seed', type=int, default=1029)
    p.add_argument('--aug', default='repo', choices=['repo', 'ultrasound'])
    p.add_argument('--skip_empty_masks', action='store_true', help='drop images whose mask is blank (normal cases)')
    p.add_argument('--num_workers', type=int, default=2, help='per GPU process')
    # student (same arguments train.py passes)
    p.add_argument('--arch', default='KMPUNet')
    p.add_argument('--norm', default='imagenet', choices=['imagenet', 'dataset'], help='input mean/std for the student: ImageNet defaults or the training-set statistics (norm_stats.json). The teacher keeps the normalisation it was trained with.')
    p.add_argument('--base_channels', type=int, default=8)
    p.add_argument('--groups', type=int, default=4)
    p.add_argument('--d_state', type=int, default=16)
    p.add_argument('--input_channels', type=int, default=3)
    p.add_argument('--num_classes', type=int, default=1)
    p.add_argument('--no_kan', action='store_true')
    # optimisation
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--lr_global', type=float, default=None,
                   help='when RESUMING: treat the run as if it had started at epoch 1 with this PEAK LR (use --warmup 0 for no warm-up) '
                        'and annealed by cosine over --epochs; the resumed epoch gets the value of that curve (see --lr_end)')
    p.add_argument('--lr_end', type=float, default=None, help='with --lr_now: LR at the last epoch (default: 1%% of --lr_now)')
    p.add_argument('--lr_now', type=float, default=None,
                   help='when RESUMING: use this LR at the first resumed epoch and cosine-decay it to 1%% by the last epoch '
                        '(replaces the original schedule; the plan is saved in last.pth and kept on later resumes)')
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--time_budget_h', type=float, default=0.0,
                   help='wall-clock budget for THIS run in hours (0 = off): after each epoch the run stops cleanly (last.pth saved) if another epoch would not fit; resume later with --resume auto')
    p.add_argument('--run_epochs', type=int, default=0, help='stop cleanly after this many epochs in THIS run (0 = run to --epochs); resume later with --resume auto')
    p.add_argument('--log_every', type=int, default=20, help='print progress every N iterations (0 = off)')
    p.add_argument('--resume', default='', help="'' = fresh run | 'auto' = <output_dir>/<name>/last.pth if present | path to last.pth / student_best.pth / raw state_dict (e.g. train.py's model.pth)")
    p.add_argument('--resume_epoch', type=int, default=None, help='weights-only checkpoints: epochs already done; sets the position in the KD (lam) and LR schedules')
    p.add_argument('--no_find_unused', action='store_true', help='DDP: faster, but errors if some parameters get no gradient')
    p.add_argument('--amp', action='store_true', help='fp16 autocast; try without it first (Mamba scan may be unstable)')
    # distillation
    p.add_argument('--teacher_ckpt', default=None)
    p.add_argument('--T', type=float, default=3.0)
    p.add_argument('--lam_start', type=float, default=1.0, help='0 = no distillation (baseline)')
    p.add_argument('--lam_end', type=float, default=0.0)
    p.add_argument('--kd_epochs', type=int, default=100,
                   help='lambda decays linearly from lam_start to lam_end over these epochs; afterwards GT loss only')
    return p.parse_args()


def lam_at(epoch, a):
    if a.lam_start == 0:
        return 0.0
    if epoch >= a.kd_epochs:
        return 0.0
    t = epoch / max(a.kd_epochs, 1)
    return a.lam_start + (a.lam_end - a.lam_start) * t


def main():
    t_start = time.time()
    a = parse()
    rank, world, local, device = dist_setup()
    seed_all(a.seed + rank)
    main_proc = rank == 0
    use_kd = a.lam_start > 0
    if use_kd and not a.teacher_ckpt:
        raise SystemExit('--teacher_ckpt is required when --lam_start > 0')
    name = a.name or ('student_kd' if use_kd else 'student_baseline')
    out = os.path.join(a.output_dir, name)
    os.makedirs(out, exist_ok=True)

    train_loader, val_loader = build_loaders(a, rank=rank, world=world)
    norm = load_norm(a)

    student = archs.__dict__[a.arch](
        a.num_classes, a.input_channels, False,           # deep_supervision must be False here
        base_channels=a.base_channels, groups=a.groups, d_state=a.d_state,
        embed_dims=[128, 160, 256], no_kan=a.no_kan,
    ).to(device)
    if main_proc:
        print(f'student parameters: {sum(p.numel() for p in student.parameters()) / 1e6:.2f}M | input norm: {a.norm} {norm}')
    resume_path = resolve_resume(a.resume, out)
    ck = None
    if resume_path:
        ck = read_ckpt(resume_path)
        load_weights(student, ck)                   # before DDP wrapping
    elif a.resume == 'auto' and main_proc:
        print('--resume auto: no last.pth found, starting fresh')
    student = wrap_ddp(student, local, world, find_unused=not a.no_find_unused)

    teacher = None
    if use_kd:
        t_ck = torch.load(a.teacher_ckpt, map_location='cpu', weights_only=False)      # NOT `ck`: that name holds the student's resume checkpoint
        teacher = build_teacher(t_ck.get('arch', 'UnetPlusPlus'), t_ck.get('encoder', 'resnet34'), None)
        teacher.load_state_dict(t_ck['model'])
        t_norm = t_ck.get('norm') or load_norm(argparse.Namespace(norm='imagenet'))     # old checkpoints used the ImageNet defaults
        if not same_norm(norm, t_norm):
            if main_proc:
                print(f'teacher was trained with input norm {t_norm}; the student uses {norm}: the teacher input is converted automatically')
            teacher = Renorm(teacher, norm, t_norm)
        teacher = teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        tm = evaluate(teacher, val_loader, device, world=world)
        if main_proc:
            print(f'teacher on the student\'s validation split: IoU {tm["iou"]:.4f} Dice {tm["dice"]:.4f} '
                  f'FP(normal) {tm["fp_rate_normal"]:.3f}')

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = warmup_cosine(opt, a.warmup, a.epochs)
    scaler = GradScaler(enabled=a.amp)

    log_path = os.path.join(out, 'log.csv')
    best, start_epoch = -1.0, 0
    if ck is not None:
        start_epoch, best, mode = restore_training_state(ck, opt, sched, scaler, a.resume_epoch)
        if main_proc:
            print(f'resumed ({mode}) from {resume_path}: continuing at epoch {start_epoch + 1}/{a.epochs}, '
                  f'best val IoU so far {best:.4f}, lam now {lam_at(start_epoch, a):.2f}')
            if mode == 'weights-only':
                print('NOTE: weights-only checkpoint -> optimizer state restarts; the LR and KD (lam) schedules continue from '
                      f'epoch {start_epoch} (use --resume_epoch N to set it).')
    if ck is None and main_proc:
        print('fresh student run: starting at epoch 1 with randomly initialised weights')
    if ck is not None and mode == 'weights-only':
        m0 = evaluate(unwrap(student), val_loader, device, world=world)     # all processes take part
        if main_proc:
            print(f'loaded student weights measured on the validation split: IoU {m0["iou"]:.4f} Dice {m0["dice"]:.4f} '
                  f'FP(normal) {m0["fp_rate_normal"]:.3f} (checkpoint metadata said IoU {best:.4f}); using the measured IoU as "best so far"')
        best = m0['iou']
    lr_plan = None
    if ck is not None:
        reset = False
        if a.lr_global is not None and a.lr_now is not None:
            raise SystemExit('use either --lr_global or --lr_now, not both')
        if a.lr_global is not None:
            lr_plan, reset = {'mode': 'global', 'lr': a.lr_global, 'warmup': a.warmup,
                              'end': a.lr_end if a.lr_end is not None else a.lr_global * 0.01}, True
        elif a.lr_now is not None:
            lr_plan, reset = {'lr': a.lr_now, 'start': start_epoch,
                              'end': a.lr_end if a.lr_end is not None else a.lr_now * 0.01}, True
        elif ck.get('lr_plan'):
            lr_plan = ck['lr_plan']
        if lr_plan:
            apply_lr_plan(opt, sched, lr_plan, a.epochs, reset_lr=reset)
            if main_proc:
                end = lr_plan.get('end', lr_plan['lr'] * 0.01)
                if lr_plan.get('mode') == 'global':
                    print(f'LR plan (global): cosine from {lr_plan["lr"]:.2e} at epoch 1 (warm-up {lr_plan.get("warmup", 0)} epochs) '
                          f'to {end:.2e} at epoch {a.epochs}; LR for epoch {start_epoch + 1} = {opt.param_groups[0]["lr"]:.2e}')
                else:
                    print(f'LR plan: {lr_plan["lr"]:.2e} at epoch {lr_plan["start"]}, cosine-decaying to {end:.2e} '
                          f'at epoch {a.epochs}; LR now {opt.param_groups[0]["lr"]:.2e}')
    elif (a.lr_now is not None or a.lr_global is not None) and main_proc:
        print('NOTE: --lr_now / --lr_global only apply when resuming; ignored for a fresh run (use --lr there).')
    if main_proc and not (ck is not None and os.path.exists(log_path)):
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'lam', 'train_loss', 'val_iou', 'val_dice', 'val_iou_pooled', 'val_fp_rate_normal'])
    if start_epoch >= a.epochs:
        if main_proc:
            print(f'nothing to do: checkpoint is already at epoch {start_epoch} >= --epochs {a.epochs}')
        dist_cleanup()
        return

    end_epoch = min(a.epochs, start_epoch + a.run_epochs) if a.run_epochs > 0 else a.epochs
    epoch_times, last_done = [], start_epoch
    if main_proc:
        print(f'this run: epochs {start_epoch + 1} to {end_epoch} of {a.epochs}')
    for epoch in range(start_epoch, end_epoch):
        lam = lam_at(epoch, a)
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        student.train()
        t0, run, n = time.time(), 0.0, 0
        for it, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(enabled=a.amp):
                s_logits = student(x)
                loss = seg_loss(s_logits, y)
                if lam > 0:
                    with torch.no_grad():
                        t_logits = teacher(x)
                    loss = loss + lam * kd_term(s_logits.float(), t_logits.float(), a.T)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), a.clip)
            scaler.step(opt)
            scaler.update()
            run += loss.item() * x.size(0)
            n += x.size(0)
            if main_proc and a.log_every and (it + 1) % a.log_every == 0:
                print(f'  epoch {epoch + 1} iter {it + 1}/{len(train_loader)} loss {loss.item():.4f} | '
                      f'{(time.time() - t0) / (it + 1):.1f} s/iter', flush=True)
        sched.step()
        run, n = reduce_sum([run, n], device, world)

        m = evaluate(unwrap(student), val_loader, device, world=world, teacher=teacher)     # all processes take part
        if main_proc:
            agree_txt = f' agree-with-teacher {m["agree_iou"]:.3f}' if teacher is not None else ''
            print(f'epoch {epoch + 1}/{a.epochs} lam {lam:.2f} loss {run / n:.4f} | val IoU {m["iou"]:.4f} '
                  f'Dice {m["dice"]:.4f} pooled {m["iou_pooled"]:.4f} FP(normal) {m["fp_rate_normal"]:.3f}{agree_txt} | {time.time() - t0:.0f}s', flush=True)
            if teacher is not None:
                agree_path = os.path.join(out, 'agree.csv')
                new_file = not os.path.exists(agree_path)
                with open(agree_path, 'a', newline='') as f:
                    w = csv.writer(f)
                    if new_file:
                        w.writerow(['epoch', 'lam', 'agree_iou_with_teacher', 'val_iou'])
                    w.writerow([epoch + 1, lam, m['agree_iou'], m['iou']])
            with open(log_path, 'a', newline='') as f:
                csv.writer(f).writerow([epoch + 1, lam, run / n, m['iou'], m['dice'], m['iou_pooled'], m['fp_rate_normal']])
            if m['iou'] > best:
                best = m['iou']
                torch.save({'model': unwrap(student).state_dict(), 'val': m, 'epoch': epoch + 1, 'args': vars(a), 'norm': norm},
                           os.path.join(out, 'student_best.pth'))
            save_last(os.path.join(out, 'last.pth'), student, opt, sched, scaler, epoch + 1, best, a, lr_plan, norm)
        last_done = epoch + 1
        epoch_times.append(time.time() - t0)
        if a.time_budget_h > 0:
            avg = sum(epoch_times) / len(epoch_times)
            used = time.time() - t_start
            over = 1.0 if used + 1.05 * avg > a.time_budget_h * 3600 else 0.0
            if reduce_sum([over], device, world)[0] > 0:            # all processes must agree, or DDP would hang
                if main_proc:
                    print(f'time budget reached: {used / 3600:.2f} h used of {a.time_budget_h:.2f} h, about {avg / 60:.0f} min per epoch -> stopping after epoch {epoch + 1}.', flush=True)
                break
    if main_proc:
        print(f'best student val IoU (per-image, lesion images): {best:.4f}')
        if last_done < a.epochs:
            print(f'stopped after epoch {last_done} of {a.epochs}: run again with --resume auto to continue.')
    dist_cleanup()


if __name__ == '__main__':
    main()
