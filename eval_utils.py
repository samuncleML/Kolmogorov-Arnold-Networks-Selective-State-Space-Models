"""Pure numpy/pandas/matplotlib helpers for evaluate_checkpoint.py (no torch needed)."""
import numpy as np
import pandas as pd


def _agg(g):
    les = g[g.gt_px > 0]
    nor = g[g.gt_px == 0]
    return pd.Series({
        'n_lesion': len(les),
        'iou_mean': les.iou.mean() if len(les) else np.nan,        # per-image mean, lesion images only
        'iou_median': les.iou.median() if len(les) else np.nan,
        'dice_mean': les.dice.mean() if len(les) else np.nan,
        'iou_pooled': g.inter.sum() / max(g.union.sum(), 1.0),     # dataset-level over all images
        'frac_iou_below_0.5': (les.iou < 0.5).mean() if len(les) else np.nan,
        'n_normal': len(nor),
        'fp_rate_normal': (nor.pred_px >= 1).mean() if len(nor) else np.nan,
    })


def summarize(df):
    """df columns: id, source, cls, gt_px, pred_px, inter, union, iou, dice  (one row per image)."""
    rows = [dict(group='ALL', **_agg(df).to_dict())]
    for s, g in df.groupby('source'):
        rows.append(dict(group=f'source={s}', **_agg(g).to_dict()))
    for (s, c), g in df.groupby(['source', 'cls']):
        rows.append(dict(group=f'{s}/{c}', **_agg(g).to_dict()))
    return pd.DataFrame(rows)


def pick_indices(df, n_vis):
    """Worst lesion images, normal images with false positives, and a few random lesion images."""
    idx = []
    les = df[df.gt_px > 0].sort_values('iou')
    idx += list(les.index[: max(1, n_vis // 2)])
    fp = df[(df.gt_px == 0) & (df.pred_px > 0)].sort_values('pred_px', ascending=False)
    idx += list(fp.index[: max(0, n_vis // 4)])
    rest = [i for i in les.index[::-1] if i not in idx]
    rng = np.random.default_rng(0)
    need = n_vis - len(idx)
    if need > 0 and rest:
        idx += list(rng.choice(rest, size=min(need, len(rest)), replace=False))
    return [int(i) for i in idx[:n_vis]]


def save_overlays(items, path):
    """items: list of dicts(title, img uint8 HxWx3, gt bool HxW, pred bool HxW)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(items)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for r, it in enumerate(items):
        img = it['img']
        for c, (name, m, col) in enumerate([('image', None, None), ('ground truth', it['gt'], (0, 255, 0)),
                                             ('prediction', it['pred'], (255, 0, 0))]):
            show = img.copy()
            if m is not None:
                show[m] = (0.55 * show[m] + 0.45 * np.array(col)).astype(np.uint8)
            axes[r, c].imshow(show)
            axes[r, c].axis('off')
            axes[r, c].set_title(it['title'] if c == 0 else name, fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
