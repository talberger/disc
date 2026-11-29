"""Figure + numbers: pix2gestalt vs Qwen-Image-Edit-2511 vs SynergyAmodal, amodal image -> Pixal3D lift (no training). Disc env.
Per instance and model: the RGBA fed to the lift, the lift rendered from the camera (shaded) and from the side (90 deg about the vertical
axis through the mesh centre), + numbers: amodal area / visible area, visible-mask pixels the mesh covers (ray cast), mesh components.
    python compare.py --ids /workspace/newm/amalt/ids.tsv --out_dir /workspace/newm/amalt/fig"""
import argparse, os, sys, json, numpy as np, torch, scipy.sparse.csgraph
from PIL import Image
sys.path.insert(0, '/workspace/disc/analysis'); sys.path.insert(0, '/workspace/disc/external/sam3d')
from build_lifted_geodesic_table import pix_rays, cast, edge_graph
from to_lift import RGL, DIST
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--ids', required=True); ap.add_argument('--out_dir', required=True); a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True); G = '/workspace/pixal3d_out/geom_full'; O = '/workspace/newm/amalt'; PX = '/workspace/pixal3d_out'
def p2g_png(c, t):   # split-mask bears: the full run's lift already came from pix2gestalt's content -> <c>_<t>_full_rgba.png (amodal_lift = that lift)
    f = f'{PX}/{c}_{t}_amodal_rgba.png'
    return f if os.path.exists(f) else f'{PX}/{c}_{t}_full_rgba.png'


ARMS = [('pix2gestalt', 'amodal', p2g_png), ('Qwen-Image-Edit-2511', 'amqwen', lambda c, t: f'{O}/rgba/{c}_{t}_amqwen_rgba.png'),
        ('SynergyAmodal', 'amsyn', lambda c, t: f'{O}/rgba/{c}_{t}_amsyn_rgba.png')]
C0 = np.array([0.0, -DIST, 0])


def render(L, V, F, H, W, side=False):
    if side:   # rotate about the camera's vertical axis through the mesh centre (glTF camera frame: y up)
        Gc = (V - C0) @ RGL; m = Gc.mean(0); Rm = np.array([[0, 0, 1.0], [0, 1, 0], [-1.0, 0, 0]]); V = ((Gc - m) @ Rm.T + m) @ RGL.T + C0
    o, dw, zc = pix_rays(L, H, W); th, pid = cast(V, F, o, dw); ok = np.isfinite(th)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    sh = np.ones(H * W); sh[ok] = 0.25 + 0.75 * np.abs((n[pid[ok]] * dw[ok]).sum(1)); return sh.reshape(H, W), ok.reshape(H, W)


rows = []; res = {}
for l in open(a.ids):
    if not l.strip(): continue
    c, i = l.split(); t = f'lvis{i}'; d = f'{O}/{c}_{t}'; photo = np.asarray(Image.open(f'{d}/{t}.png').convert('RGB')); vis = torch.load(f'{d}/{t}_mask.pth').numpy().astype(bool)
    H, W = vis.shape; row = {'c': c, 'i': i, 'photo': photo, 'vis': vis, 'arms': []}
    for name, suf, rp in ARMS:
        lf, png = f'{G}/{c}_{t}_{suf}_lift.pth', rp(c, t)
        if not (os.path.exists(lf) and os.path.exists(png)): row['arms'].append(None); continue
        rgba = np.asarray(Image.open(png).convert('RGBA')); al = rgba[..., 3] > 127
        L = torch.load(lf, map_location='cpu'); V, F = L['vertices'].numpy().astype(np.float64), L['faces'].numpy()
        front, hit = render(L, V, F, H, W); side, _ = render(L, V, F, H, W, side=True)
        ncomp, lab = scipy.sparse.csgraph.connected_components(edge_graph(V, F), directed=False); fl = np.bincount(lab[F[:, 0]]); big = float(fl.max() / fl.sum())
        m = dict(area=float(al.sum() / vis.sum()), vis_cov=float((hit & vis).sum() / vis.sum()), comps=int(ncomp), big=big)
        res.setdefault(f'{c}_{t}', {})[name] = m
        row['arms'].append(dict(name=name, rgba=rgba, front=front, side=side, m=m))
    rows.append(row)
json.dump(res, open(f'{a.out_dir}/numbers.json', 'w'), indent=1)
for c in ['bear', 'horse', 'elephant']:
    R = [r for r in rows if r['c'] == c]
    for k in range(0, len(R), 5):
        part = R[k:k + 5]; fig, ax = plt.subplots(len(part), 10, figsize=(30, 3.3 * len(part)), squeeze=False)
        for r, row in enumerate(part):
            p = row['photo'].astype(float) / 255; v = row['vis']; ax[r, 0].imshow(np.where(v[..., None], p, p * 0.35 + 0.4), interpolation='nearest')
            ax[r, 0].set_title(f"{c} {row['i']}\nphoto, visible mask", fontsize=10)
            for j, arm in enumerate(row['arms']):
                if arm is None: [ax[r, 1 + 3 * j + q].set_title(ARMS[j][0] + '\n(missing)', fontsize=9) for q in range(3)]; continue
                rg = arm['rgba'].astype(float) / 255; ax[r, 1 + 3 * j].imshow(rg[..., :3] * rg[..., 3:] + (1 - rg[..., 3:]), interpolation='nearest')
                mm = arm['m']; ax[r, 1 + 3 * j].set_title(f"{arm['name']}\narea x{mm['area']:.2f}", fontsize=10)
                ax[r, 2 + 3 * j].imshow(arm['front'], cmap='gray', vmin=0, vmax=1, interpolation='nearest'); ax[r, 2 + 3 * j].set_title(f"lift, camera view\nvisible covered {mm['vis_cov']:.2f}", fontsize=10)
                ax[r, 3 + 3 * j].imshow(arm['side'], cmap='gray', vmin=0, vmax=1, interpolation='nearest'); ax[r, 3 + 3 * j].set_title(f"lift, side view\n{mm['comps']} parts, largest {mm['big']:.2f}", fontsize=10)
        for x in ax.ravel(): x.axis('off')
        fig.tight_layout(); fig.savefig(f'{a.out_dir}/amalt_{c}_{k // 5}.png', dpi=140, bbox_inches='tight'); plt.close(fig)
print('COMPARE DONE')
