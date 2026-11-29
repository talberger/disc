"""Figure of the SynergyAmodal sweep (syn_sweep.sh): per instance, input + visible mask, then every config's completion (RGB on white
where its mask is), on the run crop. Disc env.   python sweep_fig.py --out_dir /workspace/newm/amalt/sweep"""
import argparse, os, glob, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--out_dir', required=True); ap.add_argument('--erodes', default='1,5'); a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True); O = '/workspace/newm/amalt'; ER = a.erodes.split(',')
CFG = [(c, t, e, s) for c in ('c0', 'c1') for t in ('1', '3') for e in ER for s in ('0', '1')]
CAP = {'c0': '"a <class>"', 'c1': '"a complete <class>, whole body"'}
for l in open(f'{O}/jobs_sweep.tsv'):
    d, t, c = l.split(); g = np.load(f'{d}/{t}_amodal_input_1024.npz'); im = g['image'].astype(float) / 255; v = g['mask'] > 127
    fig, ax = plt.subplots(2, 9, figsize=(27, 6.6)); ax = ax.ravel()
    ax[0].imshow(np.where(v[..., None], im, im * 0.35 + 0.4)); ax[0].set_title(f'{c} {t[4:]}\ninput, visible mask', fontsize=10)
    ref = f'{d}/{t}_amodal_samples_syn.npz'
    if os.path.exists(ref):
        z = np.load(ref); ax[9].imshow(np.where(z['amodal'][0][..., None], z['preds'][0] / 255, 1.0)); ax[9].set_title('earlier run (defaults)', fontsize=9)
    k = 1
    for cf in CFG:
        if k == 9: k = 10
        f = f'{d}/{t}_amodal_samples_sw_{cf[0]}_t{cf[1]}_e{cf[2]}_s{cf[3]}.npz'
        if os.path.exists(f):
            z = np.load(f); ax[k].imshow(np.where(z['amodal'][0][..., None], z['preds'][0] / 255, 1.0))
        ax[k].set_title(f'{CAP[cf[0]]}\ncfg_text {cf[1]}, erode {cf[2]}, seed {cf[3]}', fontsize=8); k += 1
    for x in ax: x.axis('off')
    fig.tight_layout(); fig.savefig(f'{a.out_dir}/sweep_{c}_{t}.png', dpi=110, bbox_inches='tight'); plt.close(fig)
print('SWEEP FIG DONE')
