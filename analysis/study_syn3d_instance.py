"""Instance study for Syn3D (SynergyAmodal + 3D centres + 3 distance bands; Tal, 2026-12-01): where does it break?
Figures (out_dir/<tag>_*.png):
  1 pipeline  : photo + visible mask | amodal RGBA (SynergyAmodal) | the lift from the camera, the side and the top
  2 centres   : the 2048 centres (geodesic FPS on the lift, as build_lifted_geodesic_table.py --centers fps) on the photo and on the lift
  3 bands_<k> : one random centre: its lifted geodesic distance over the mask, the 3 bands (edges from the run's train log, shared by all
                centres), and per band some neighbours with their geodesic paths (projected on the photo: solid = visible, dotted =
                hidden behind the visible surface; and on the lift from the side)
Same mesh processing as the table builder (decimation, largest component, pix_map triangle = raycast_pix_vertex).
  python analysis/study_syn3d_instance.py --lift <lift.pth> --rgba <rgba.png> --run_dir <runs_*/lvis<i>> --tag lvis<i> \\
      --train_log <stage1 OUT>/lifted_amsyn.train.log --out_dir <dir> [--n_centres_show 3 --per_band 4]"""
import argparse, os, re, sys
import numpy as np, scipy.sparse.csgraph, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_lifted_geodesic_table import decimate, edge_graph, raycast_pix_vertex, fps_centres
from plot_lifted_geodesic_paths import path_from_pred, project
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--lift', required=True); ap.add_argument('--rgba', required=True); ap.add_argument('--run_dir', required=True)
ap.add_argument('--tag', required=True); ap.add_argument('--train_log', default=None); ap.add_argument('--out_dir', required=True)
ap.add_argument('--n_centres', type=int, default=2048); ap.add_argument('--n_centres_show', type=int, default=3)
ap.add_argument('--per_band', type=int, default=4); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--dpi', type=int, default=140)
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True); T = a.tag; O = lambda n: os.path.join(a.out_dir, f'{T}_{n}.png')
photo = np.asarray(Image.open(f'{a.run_dir}/{T}.png').convert('RGB')); vis = torch.load(f'{a.run_dir}/{T}_mask.pth').numpy().astype(bool)
H, W = vis.shape; rgba = np.asarray(Image.open(a.rgba).convert('RGBA')).astype(float) / 255
lift = torch.load(a.lift, map_location='cpu'); cam, box = lift['camera'], lift['crop_box']
V, F = decimate(lift['vertices'].numpy(), lift['faces'].numpy(), 200000); G = edge_graph(V, F)
_, lab = scipy.sparse.csgraph.connected_components(G, directed=False); big = np.bincount(lab).argmax()
pv, hit = raycast_pix_vertex(lift, V, F[lab[F[:, 0]] == big], H, W)
rows, cols = np.nonzero(vis); nodes = np.arange(len(rows)); pix_v = pv[rows, cols]
print(f'{T}: {len(V)} verts, largest component {100 * (lab == big).mean():.1f}%, mask px {len(rows)}, ray miss {100 * (~hit[vis]).mean():.1f}%', flush=True)
zr, zc_, zd = project(V, cam, box)
# depth buffer of the decimated lift in our crop, for hidden / visible path parts
zbuf = np.full((H, W), np.inf); ri, ci = np.round(zr).astype(int), np.round(zc_).astype(int); ok = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
np.minimum.at(zbuf, (ri[ok], ci[ok]), zd[ok]); ext = float(np.ptp(V, 0).max())
sub = np.random.RandomState(0).choice(np.nonzero(lab == big)[0], min(40000, int((lab == big).sum())), replace=False)
VIEWS = [('camera', lambda P: (project(P, cam, box)[1], project(P, cam, box)[0])), ('side', lambda P: (P[:, 1], P[:, 2])), ('top', lambda P: (P[:, 0], P[:, 1]))]


def mesh_view(ax, name, f, colour=None):
    x, y = f(V[sub]); ax.scatter(x, y, s=0.15, c=colour if colour is not None else '0.6', cmap='viridis'); ax.set_aspect('equal'); ax.axis('off')
    if name == 'camera': ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_title(f'lift, {name} view', fontsize=10)


# 1 pipeline
fig, ax = plt.subplots(1, 5, figsize=(26, 5.6))
ax[0].imshow(photo * (0.35 + 0.65 * vis[..., None]) / 255, interpolation='nearest'); ax[0].set_title(f'{T}\nphoto, visible mask', fontsize=10)
ax[1].imshow(rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:]), interpolation='nearest'); ax[1].contour(vis, [0.5], colors='r', linewidths=0.8)
ax[1].set_title(f'amodal RGBA (SynergyAmodal), red = visible\nalpha {100 * (rgba[..., 3] > 0.5).mean():.0f}% of crop, x{(rgba[..., 3] > 0.5).sum() / vis.sum():.2f} visible', fontsize=10)
dcol = zd[sub]
for k, (n, f) in enumerate(VIEWS): mesh_view(ax[k + 2], n, f, dcol)
ax[2].set_title('lift, camera view (colour = depth)', fontsize=10)
for x in ax[:2]: x.axis('off')
fig.tight_layout(); fig.savefig(O('1_pipeline'), dpi=a.dpi); plt.close(fig)

# 2 centres
fs = f'{a.run_dir}/{T}_fine_segments.pth'
coords, table = fps_centres(G, pix_v, nodes, rows, cols, vis, hit, a.n_centres, fs if os.path.exists(fs) else None, 0)
cv = pv[coords[:, 0], coords[:, 1]]
fig, ax = plt.subplots(1, 4, figsize=(24, 6))
ax[0].imshow(photo, interpolation='nearest'); ax[0].scatter(coords[:, 1], coords[:, 0], s=2, c='yellow')
ax[0].imshow(np.where(vis & ~hit, 1.0, np.nan), cmap='autumn', alpha=0.8, vmin=0, vmax=1, interpolation='nearest')
ax[0].set_title(f'{len(coords)} centres (3D FPS) on the photo; red = ray miss ({100 * (~hit[vis]).mean():.1f}% of mask)', fontsize=10); ax[0].axis('off')
for k, (n, f) in enumerate(VIEWS):
    mesh_view(ax[k + 1], n, f); x, y = f(V[cv]); ax[k + 1].scatter(x, y, s=3, c='r'); ax[k + 1].set_title(f'centres on the lift, {n} view', fontsize=10)
fig.tight_layout(); fig.savefig(O('2_centres'), dpi=a.dpi); plt.close(fig)

# 3 bands
edges = None
if a.train_log and os.path.exists(a.train_log):
    m = re.search(r'edges \[([0-9.]+), ([0-9.]+)\]', open(a.train_log).read()); edges = (float(m.group(1)), float(m.group(2))) if m else None
if edges is None:
    q = np.quantile(table[:, pix_v][:, ::7], [1 / 3, 2 / 3]); edges = (float(q[0]), float(q[1]))
print('band edges', edges)
rng = np.random.RandomState(a.seed); bc = ['tab:green', 'tab:orange', 'tab:purple']
for s, ci_ in enumerate(rng.choice(len(coords), a.n_centres_show, replace=False)):
    C = coords[ci_]; D, P = scipy.sparse.csgraph.dijkstra(G, directed=False, indices=int(cv[ci_]), return_predecessors=True)
    dpx = D[pix_v]; band = np.digitize(dpx, edges); dmap = np.full((H, W), np.nan); dmap[rows, cols] = dpx
    fig, ax = plt.subplots(2, 4, figsize=(26, 12))
    im = ax[0, 0].imshow(dmap, cmap='turbo', interpolation='nearest'); plt.colorbar(im, ax=ax[0, 0], fraction=0.04)
    ax[0, 0].contour(dmap, list(edges), colors='w', linewidths=1.2); ax[0, 0].plot(C[1], C[0], 'w*', ms=16, mec='k')
    ax[0, 0].set_title(f'centre {ci_} at (row {C[0]}, col {C[1]}): lifted geodesic distance\nwhite = band edges {edges}', fontsize=10)
    ax[1, 0].imshow(photo, interpolation='nearest'); bm = np.full((H, W), np.nan); bm[rows, cols] = band
    ax[1, 0].imshow(bm, cmap=matplotlib.colors.ListedColormap(bc), alpha=0.45, vmin=-0.5, vmax=2.5, interpolation='nearest'); ax[1, 0].plot(C[1], C[0], 'w*', ms=16, mec='k')
    ax[1, 0].set_title('bands: green near, orange mid, purple far', fontsize=10)
    for b in range(3):
        idx = np.nonzero(band == b)[0]; pick = rng.choice(idx, min(a.per_band, len(idx)), replace=False) if len(idx) else []
        A1, A2 = ax[0, b + 1], ax[1, b + 1]
        A1.imshow(photo, interpolation='nearest'); A1.imshow(np.where(bm == b, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap([bc[b]]), alpha=0.3, interpolation='nearest')
        mesh_view(A2, 'side', VIEWS[1][1])
        for j, p in enumerate(pick):
            path = path_from_pred(P, int(pix_v[p])); r, c, dep = project(V[path], cam, box)
            rr, cc = np.clip(np.round(r).astype(int), 0, H - 1), np.clip(np.round(c).astype(int), 0, W - 1)
            hidden = dep > zbuf[rr, cc] + 0.02 * ext; col = plt.cm.tab10(j)
            A1.plot(c, r, ':', c=col, lw=1.6); A1.plot(np.where(hidden, np.nan, c), r, '-', c=col, lw=2.4)
            A1.plot(cols[p], rows[p], 'o', c=col, ms=8, mec='k'); A1.annotate(f'{dpx[p]:.2f}', (cols[p] + 5, rows[p] - 5), color='w', fontsize=9, weight='bold')
            x, y = VIEWS[1][1](V[path]); A2.plot(x, y, '-', c=col, lw=2.2)
        A1.plot(C[1], C[0], 'w*', ms=16, mec='k'); A1.set_xlim(0, W); A1.set_ylim(H, 0)
        x, y = VIEWS[1][1](V[[cv[ci_]]]); A2.plot(x, y, 'k*', ms=14)
        A1.set_title(f'band {b} ({["near", "mid", "far"][b]}): {len(idx)} px; {len(pick)} neighbours, paths on the photo\nsolid = visible, dotted = hidden', fontsize=10)
        A2.set_title(f'band {b}: the same paths on the lift (side view)', fontsize=10)
    for x in ax.ravel()[:]: x.set_xticks([]); x.set_yticks([])
    fig.tight_layout(); fig.savefig(O(f'3_bands_{s}'), dpi=a.dpi); plt.close(fig); print('saved bands', s, flush=True)
print('STUDY DONE', a.out_dir)
