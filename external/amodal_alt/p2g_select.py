"""pix2gestalt sample choice (Tal, 2026-11-29, horse 215349: one of the 3 samples is the whole horse without straps, but the 'auto' choice --
the sample that agrees most with the merged mask -- keeps the strap holes). New rule, NO hole filling: among the samples that cover the
visible mask (within 2 points of the best), the one with the fewest holes (pixels enclosed by its mask but not in it, / its area).
Figure per instance: input + visible mask | the 3 samples (RGB on white where the mask is) with coverage / holes / area, the 'auto'
choice framed blue, the new one green. Writes <out_dir>/p2g_select.json {key: {auto, new, per-sample numbers}}. Disc env.
    python p2g_select.py --ids /workspace/newm/amalt/ids.tsv --out_dir /workspace/newm/amalt/p2gsel"""
import argparse, os, json, numpy as np, torch
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--ids', required=True); ap.add_argument('--out_dir', required=True); a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True); R = '/workspace/disc/data/densepose_lvis'
L = {'bear': 'runs_full_poly/lvis{i}', 'horse': 'lifted_horse/lvis{i}/amodal', 'elephant': 'lifted_elephant/lvis{i}/amodal'}
res = {}; rows = []
for l in open(a.ids):
    if not l.strip(): continue
    c, i = l.split(); d = f'{R}/{L[c].format(i=i)}'; t = f'lvis{i}'
    g = np.load(f'{d}/{t}_amodal_input.npz'); s = np.load(f'{d}/{t}_amodal_samples.npz'); vis = g['mask'] > 127
    ref = torch.load(f'{d}/{t}_amodal_mask.pth').numpy().astype(bool) if os.path.exists(f'{d}/{t}_amodal_mask.pth') else None
    num = []
    for m in s['amodal']:
        cov = float((m & vis).sum() / max(vis.sum(), 1)); holes = float((ndi.binary_fill_holes(m) & ~m).sum() / max(m.sum(), 1))
        num.append(dict(cov=cov, holes=holes, area=float(m.sum() / max(vis.sum(), 1))))
    best = max(n['cov'] for n in num); ok = [k for k, n in enumerate(num) if n['cov'] >= best - 0.02]
    new = min(ok, key=lambda k: num[k]['holes'])
    # 'auto' as make_amodal_rgba.py: IoU with the merged mask -- here on the 256 grid (the merged mask is on the run crop: approximated by the
    # majority vote of the 3 samples, which is how merge_amodal_mask.py builds it)
    vote = np.sum(s['amodal'], 0) >= 2; auto = int(np.argmax([(m & vote).sum() / max((m | vote).sum(), 1) for m in s['amodal']]))
    res[f'{c}_{t}'] = dict(auto=auto, new=new, samples=num); rows.append((c, i, g, s, num, auto, new))
json.dump(res, open(f'{a.out_dir}/p2g_select.json', 'w'), indent=1)
for k in range(0, len(rows), 6):
    part = rows[k:k + 6]; fig, ax = plt.subplots(len(part), 4, figsize=(13, 3.4 * len(part)), squeeze=False)
    for r, (c, i, g, s, num, auto, new) in enumerate(part):
        im = g['image'].astype(float) / 255; v = g['mask'] > 127
        ax[r, 0].imshow(np.where(v[..., None], im, im * 0.35 + 0.4), interpolation='nearest'); ax[r, 0].set_title(f'{c} {i}\ninput, visible mask', fontsize=10)
        for j in range(3):
            m = s['amodal'][j]; p = s['preds'][j].astype(float) / 255; x = ax[r, 1 + j]
            x.imshow(np.where(m[..., None], p, 1.0), interpolation='nearest'); n = num[j]
            tag = ('  [today + new]' if j == auto == new else '  [today]' if j == auto else '  [new]' if j == new else '')
            x.set_title(f'sample {j}{tag}\ncovers visible {n["cov"]:.2f}, holes {n["holes"]:.3f}, area x{n["area"]:.2f}', fontsize=9)
            col = 'limegreen' if j == new else 'royalblue' if j == auto else None
            if col:
                for sp in x.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(4)
            x.set_xticks([]); x.set_yticks([])
        ax[r, 0].axis('off')
    fig.tight_layout(); fig.savefig(f'{a.out_dir}/p2g_select_{k // 6}.png', dpi=140, bbox_inches='tight'); plt.close(fig)
ch = sum(v['auto'] != v['new'] for v in res.values()); print(f'P2G SELECT DONE: choice changes in {ch} of {len(res)}')
