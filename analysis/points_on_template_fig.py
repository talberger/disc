"""GT vs predicted vertices (any arms) on the checker16 template. python analysis/points_on_template_fig.py <class> <ann_id> <arms.json: {"GT": [...], "<arm>": [...]}>; reads study<id>/run/lvis<id>{.png,_gt.pth}"""
import numpy as np, torch, trimesh, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image
import sys, json
C, TAG = sys.argv[1], sys.argv[2]; T = TAG; D = f'data/densepose_lvis/sam3d_failures/newmethods/study{T}/'; A = json.load(open(sys.argv[3]))
G = np.load(f'data/densepose_lvis/eval_shic_{C}/{C}_heat_geodesics_228.npy')
PLY = {'bear': 'demo/shic/colored_mesh/bear_shic_normalized_mesh_checker16_uv_color.ply'}.get(C, f'demo/shic/colored_mesh/{C}_mesh_checker16_uv_color.ply')
gt = torch.load(D + f'run/lvis{T}_gt.pth', map_location='cpu'); photo = np.asarray(Image.open(D + f'run/lvis{T}.png').convert('RGB'))
rows, cols = np.asarray(gt['rows']), np.asarray(gt['cols']); GV = A['GT']
MK = ['o', 's', '^', 'v', 'D', 'P']; ARMS = [(n, v, MK[k], 15 if k == 0 else 11) for k, (n, v) in enumerate(A.items())]
# template in OBJ file order (open3d reorders), mapped into the checker16 frame by bbox (uniform scale)
ov = np.array([l.split()[1:4] for l in open(f'demo/shic/shapes/{C}.obj') if l.startswith('v ')], float)
m = trimesh.load(PLY, process=False); V = np.asarray(m.vertices); F = np.asarray(m.faces)
s = np.ptp(V, 0).max() / np.ptp(ov, 0).max(); ov = (ov - (ov.min(0) + ov.max(0)) / 2) * s + (V.min(0) + V.max(0)) / 2
col = (np.asarray(m.visual.vertex_colors)[:, :3] / 255.0)[F].mean(1)
pc = ['#ff2a2a', '#1e90ff', '#ffd400']  # one colour per GT point
fig = plt.figure(figsize=(26, 8.5)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1.3, 1.3, 1.3, 1.3])
ax = fig.add_subplot(gs[0]); ax.imshow(photo, interpolation='nearest'); ax.axis('off')
for i in range(len(GV)):
    ax.plot(cols[i], rows[i], 'o', c=pc[i], ms=12, mec='k', mew=1.5); ax.annotate(str(i + 1), (cols[i] + 8, rows[i] - 8), color='w', fontsize=14, weight='bold')
ax.set_title(f'{C} {TAG}: the GT points', fontsize=12)
txt = []
for n, pv, _, _ in ARMS[1:]:
    e = G[GV, pv]; txt.append(f'{n}: ' + ', '.join(f'{x:.0f}' for x in e) + f'  (mean {e.mean():.1f})')
for k, az in enumerate((30, 120, 210, 300)):
    ax = fig.add_subplot(gs[k + 1]); a = np.radians(az); R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    e = np.radians(15); Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]]); M = (Rx @ R).T
    W = V @ M; T = W[F]; nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    o = np.argsort(T[:, :, 2].mean(1)); o = o[(nrm[:, 2] > 0)[o]]
    ax.add_collection(PolyCollection(T[o][:, :, :2], facecolors=np.clip(col[o] * (0.45 + 0.55 * np.abs(nrm[o, 2]))[:, None], 0, 1), edgecolors='none'))
    # visibility of a point: nothing in front of it within a small radius
    for n, pv, mk, ms in ARMS:
        for i, v in enumerate(pv):
            p = ov[v] @ M; d = np.linalg.norm(W[:, :2] - p[:2], axis=1); front = (d < 0.02) & (W[:, 2] > p[2] + 0.04)
            hid = front.any()
            ax.plot(p[0], p[1], mk, c=pc[i], ms=ms, mec='k', mew=1.4 if not hid else 0.6, alpha=1 if not hid else 0.35, zorder=5)
    ax.set_xlim(W[:, 0].min() - .05, W[:, 0].max() + .05); ax.set_ylim(W[:, 1].min() - .05, W[:, 1].max() + .05); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(f'template, azimuth {az}', fontsize=11)
h = [plt.Line2D([], [], ls='', marker=mk, c='0.7', mec='k', ms=ms, label=n) for n, _, mk, ms in ARMS]
fig.legend(handles=h, loc='lower center', ncol=len(ARMS), fontsize=12, frameon=False, bbox_to_anchor=(0.6, 0.0))
fig.suptitle('point colour = GT point (1 red, 2 blue, 3 yellow); shape = method; faded = hidden behind the mesh\n' + ' | '.join(txt) + '   [geodesic error, 228-normalised]', fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 0.92)); fig.savefig(D + f'lvis{TAG}_4_points_on_template.png', dpi=140); print('ok')
