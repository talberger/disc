# template -> lift deformation (SemGeo-Gen CPA), one horse: image, lift, deformed template (camera + side), silhouette vs mask, GT points
import sys, json, numpy as np, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image
sys.path.insert(0, 'analysis'); import build_lifted_geodesic_table as B
i, var, out = sys.argv[1:4]; I = f'data/densepose_lvis/sam3d_failures/newmethods/full/inv{i}/'
d = np.load(f'data/deform/d{i}_{var}.npz'); lift = torch.load(f'data/pvc_archive/geom_full_p2g/horse_lvis{i}_amodal_lift.pth', map_location='cpu')
LV, LF = B.decimate(lift['vertices'].numpy(), lift['faces'].numpy(), 40000)
ph = np.asarray(Image.open(I + f'lvis{i}.png').convert('RGB')); m = np.asarray(torch.load(I + f'lvis{i}_amodal_mask.pth', map_location='cpu')).astype(bool)
g = torch.load(I + f'lvis{i}_gt.pth', map_location='cpu'); gr, gc = g['rows'].numpy(), g['cols'].numpy()
main = json.load(open(I + 'eval_stage1_main.json'))['arms']['lifted_amodal_a1']['soft_snap']['per_point']; sh = json.load(open(I + 'shic.json'))['per_point']
COL = ['#e6194b', '#1e6bff', '#2ca02c']
def rot(az, el):
    t = np.radians(az); R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    e = np.radians(el); Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]]); return (Rx @ R).T
def mesh(ax, V, F, M, col=(.6, .6, .6), lim=None, flip=-1):
    Wv = V @ M; Wv[:, 1] *= flip; T = Wv[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    o = np.argsort(T[:, :, 2].mean(1)); sh_ = (.35 + .6 * np.abs(n[o, 2]))[:, None] * np.array(col)[None]
    ax.add_collection(PolyCollection(T[o][:, :, :2], facecolors=sh_, edgecolors='none'))
    L = lim if lim is not None else (Wv[:, :2].min(0) - .03, Wv[:, :2].max(0) + .03)
    ax.set_xlim(L[0][0], L[1][0]); ax.set_ylim(L[0][1], L[1][1]); ax.set_aspect('equal'); ax.axis('off'); return L
fig, ax = plt.subplots(1, 6, figsize=(28, 8.5))
a = ax[0]; o = ph.astype(float) * .5; o[m] = o[m] * .6 + np.array([255, 200, 0]) * .4; a.imshow(o.astype(np.uint8), interpolation='nearest')
for k in range(3): a.plot(gc[k], gr[k], 'o', c=COL[k], ms=11, mec='w', mew=2)
a.set_title(f'image, amodal mask (yellow), GT points 1/2/3', fontsize=12); a.axis('off')
L = mesh(ax[1], LV, LF, rot(0, 0)); ax[1].set_title(f'lift (old, 11-23), camera view\nIoU vs amodal mask {float(d["lift_iou"]):.3f}', fontsize=12)
mesh(ax[2], d['deformed'], d['faces'], rot(0, 0), col=(.55, .7, .95), lim=L); ax[2].set_title(f'template deformed to the lift, camera view\nIoU vs amodal mask {float(d["iou"]):.3f} (only aligned: {float(d["iou_aligned"]):.3f})', fontsize=12)
L2 = mesh(ax[3], LV, LF, rot(90, 0), col=(.75, .75, .75)); mesh(ax[3], d['deformed'], d['faces'], rot(90, 0), col=(.55, .7, .95), lim=L2)
ax[3].set_title('side view: lift (grey) + deformed template (blue)', fontsize=12)
a = ax[4]; hit = d['hit']; s = np.zeros(m.shape + (3,)); s[m & hit] = [.2, .7, .2]; s[m & ~hit] = [.9, .2, .2]; s[~m & hit] = [.2, .4, .95]
a.imshow(s, interpolation='nearest'); a.axis('off'); a.set_title('rays: green = mask + template hit\nred = mask missed, blue = template outside mask', fontsize=12)
ov = np.array([l.split()[1:4] for l in open('demo/shic/shapes/horse.obj') if l.startswith('v ')], float)
tf = np.array([[int(x.split('/')[0]) - 1 for x in l.split()[1:4]] for l in open('demo/shic/shapes/horse.obj') if l.startswith('f ')])
a = ax[5]; mesh(a, ov, tf, rot(30, 15), flip=1); M = rot(30, 15); P = lambda v: (ov[v] @ M)
for k in range(3):
    q = P(int(g['vertex'][k])); a.plot(q[0], q[1], '*', c=COL[k], ms=22, mec='k', mew=1.2, zorder=6)
    q = P(int(d['pv'][gr[k], gc[k]])); a.plot(q[0], q[1], 'o', c=COL[k], ms=11, mec='k', mew=1.5, zorder=7)
e = d['err']; a.set_title('template: star = GT, circle = the GT pixel\nray-cast on the deformed template\n' + '\n'.join(
    f'p{k + 1}: {e[k]:.0f} (main {main[k]:.0f}, SHIC {sh[k]:.0f})' for k in range(3)), fontsize=11)
fig.suptitle(f'horse {i}: canonical template deformed onto the lift with SemGeo-Gen CPA (their code; 6^3 control grid, 3000 Adam steps, smoothness 0.3).\n'
             f'Variant {var}: alignment = {var.split("_")[0]} ({"rotation scan + Chamfer, no model" if var.startswith("scan") else "our " + var.split("_")[0] + " pixel map"}), '
             f'Chamfer = {"symmetric" if var.endswith("sym") else "lift->template x3"}.\nNo training: each pixel = the template vertex its ray hits. Errors = heat geodesic /228 (eval)', fontsize=12)
plt.tight_layout(rect=(0, 0, 1, .88)); plt.savefig(out, dpi=140); print('ok')
