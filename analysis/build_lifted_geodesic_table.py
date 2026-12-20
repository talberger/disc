"""LIFTED 2D geodesic table (Pixal3D direction, Tal + Itai 2026-10-25): the pixel-to-pixel distances of rkd_spatial measured as geodesics
on a 3D mesh lifted from the photo (external/pixal3d/lift.py), instead of 2D geodesics inside the mask.

Takes an EXISTING 2D table of the same instance (analysis/build_geodesic_tables.py: same mask, same 2048 centres, same seed) and replaces only
its distances, so the file is a drop-in --geo_table_2d_path: coords / pixel_to_node / geodesic_safe_mask / object_mask_path / seed are copied
unchanged and train_relational_loss.py's consistency checks pass as before. Feed the printed lifted diameter as --geo_diag_2d.

Steps: lifted mesh (Pixal3D: ~2-3 M vertices) -> quadric decimation to --target_faces -> largest connected component -> every mask pixel gets
the decimated vertex nearest (in 3D) to the first surface point a camera ray through it hits (rays that miss: the nearest pixel that has one;
--pix_map triangle: a vertex of the decimated triangle the ray hits, so never the inner skin of the double shell) ->
Dijkstra on the decimated mesh's EDGE graph (edge length = Euclidean; overestimates the true surface geodesic by a roughly uniform factor,
which the diameter normalisation cancels to first order) from every centre's vertex -> table[i, n] = d(centre_i, pixel n).
Diameter = double sweep over the vertices of the mask pixels (visible-to-visible, like true_diameter_2d).

Run in the disc env (Run:ai tberger3-disc-gpu2 or a pod), e.g.
  python analysis/build_lifted_geodesic_table.py --lift_path <tag>_lift.pth --table_2d <..._mask_geo_table_2d_seed0.pth> \\
      --out_path <dir>/<tag>_mask_geo_table_lifted_seed0.pth [--gt_path <tag>_gt.pth --check_png <png>]
"""
import argparse, json, os, sys, time
import numpy as np
import scipy.ndimage
import scipy.sparse
import scipy.sparse.csgraph
import torch
from scipy.spatial import cKDTree


def decimate(V, F, target_faces):
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V.astype(np.float64)), o3d.utility.Vector3iVector(F.astype(np.int32)))
    m.remove_duplicated_vertices(); m.remove_degenerate_triangles()
    if len(m.triangles) > target_faces:
        m = m.simplify_quadric_decimation(target_faces)
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices), np.asarray(m.triangles)


def pix_rays(lift, H, W):
    """Camera rays through the pixel centres of OUR crop: origin [3], unit directions [H * W, 3] (world), and the factor that turns a
    distance along a ray into camera depth (along the optical axis, as plot_lifted_geodesic_paths.project's depth)."""
    import math
    cam, (x0, y0, S) = lift['camera'], lift['crop_box']
    f = (16.0 / math.tan(cam['camera_angle_x'] / 2)) * S / 32.0          # as plot_lifted_geodesic_paths.project
    r, c = np.mgrid[0:H, 0:W].reshape(2, -1) + 0.5                        # splat floors, so pixel (r, c) covers [r, r + 1)
    dc = np.stack([(c - S / 2 - x0) / f, -(r - S / 2 - y0) / f, -np.ones_like(c)], 1)
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]); o = np.array([0.0, -cam['distance'], 0])
    dw = dc @ R.T; dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    return o, dw, -dc[:, 2] / np.linalg.norm(dc, axis=1)


def cast(V, F, o, dw):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(np.asarray(V, np.float32), np.asarray(F, np.uint32))
    res = sc.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(o, dw.shape), dw].astype(np.float32)))
    return res['t_hit'].numpy().astype(np.float64), res['primitive_ids'].numpy()


def raycast_pix_point(lift, H, W):
    """Per pixel of OUR crop: the first surface point a camera ray through the pixel centre hits (Tal, 2026-11-08). lift.py's pix_vertex is a
    VERTEX splat: where no front vertex falls in a pixel but a back one does, the pixel sees through to the back (171627 rep 3 -> x3).
    Returns points [H, W, 3] (world, nan where the ray misses), depth [H, W] (camera depth, inf where it misses)."""
    o, dw, zc = pix_rays(lift, H, W)
    th, _ = cast(lift['vertices'].numpy(), lift['faces'].numpy(), o, dw)
    P = o + th[:, None] * dw; P[~np.isfinite(th)] = np.nan
    return P.reshape(H, W, 3), (th * zc).reshape(H, W)


def raycast_pix_vertex(lift, V, F, H, W):
    """Per pixel of OUR crop: a vertex of the triangle of (V, F) the camera ray hits first, the one nearest the hit; pixels the ray misses
    take the nearest pixel's (Tal, 2026-11-11). (V, F) = the DECIMATED mesh the geodesics run on. The remeshed lift is a thin double shell
    (remesh_lift.py's narrow-band remesh wraps the open decoded surface on both sides, the two skins ~0.25 % of the bear apart), so the
    decimated vertex nearest in 3D to a hit on the full mesh is often on the INNER skin, a long way round on the surface
    (analysis/lifted_sheet_check.py, lvis151955: 21-25 % of the amodal lift's pixels). Returns vertex ids [H, W], hit [H, W] bool."""
    o, dw, _ = pix_rays(lift, H, W)
    th, pid = cast(V, F, o, dw); ok = np.isfinite(th); tri = F[pid[ok]]
    k = np.argmin(np.linalg.norm(V[tri] - (o + th[ok, None] * dw[ok])[:, None], axis=2), 1)
    pv = np.zeros(H * W, np.int64); pv[ok] = tri[np.arange(len(tri)), k]; pv, ok = pv.reshape(H, W), ok.reshape(H, W)
    _, (ir, ic) = scipy.ndimage.distance_transform_edt(~ok, return_indices=True)
    return pv[ir, ic], ok


def pix_points(lift, H, W, splat=False):
    """[H, W, 3] world point per pixel for the pixel -> vertex step (raycast_pix_point), pixels the ray misses filled from the nearest one.
    splat=True: lift.py's vertex splat lift['pix_vertex'] instead (the 2026-10-27 full run; 6111 study, 2026-11-15)."""
    if splat:
        pv = lift['pix_vertex'].numpy(); has = pv >= 0; P = lift['vertices'].numpy()[np.maximum(pv, 0)]
    else:
        P, _ = raycast_pix_point(lift, H, W); has = np.isfinite(P[..., 0])
    _, (ir, ic) = scipy.ndimage.distance_transform_edt(~has, return_indices=True)
    return P[ir, ic], has


_DJ = {}
def _dj_chunk(idx):
    return scipy.sparse.csgraph.dijkstra(_DJ['G'], directed=False, indices=idx)[:, _DJ['cols']].astype(np.float32)


def dijkstra_cols(G, sources, cols, workers=None):
    """dijkstra(G, indices=sources)[:, cols] as float32, the sources split over processes (2026-11-17: the lifted table was ~1/3 of a
    stage-1 instance, single-threaded). Same numbers as one call; DIJKSTRA_WORKERS=1 runs it in this process."""
    workers = workers or int(os.environ.get('DIJKSTRA_WORKERS', min(4, os.cpu_count() or 1)))
    _DJ['G'], _DJ['cols'] = G, cols
    chunks = [c for c in np.array_split(np.asarray(sources), max(1, workers) * 4) if len(c)]
    if workers <= 1 or len(chunks) <= 1:
        return np.concatenate([_dj_chunk(c) for c in chunks])
    import multiprocessing as mp
    with mp.get_context('fork').Pool(workers) as pool:
        return np.concatenate(pool.map(_dj_chunk, chunks))


def fps_centres(G, pix_v, nodes, rows, cols, safe, has, n, fine_seg_path=None, seed=0):
    """n centre pixels by geodesic farthest-point sampling on the lift graph G (Tal, 2026-11-30: centres evenly spread over the 3D
    surface, not uniform over pixels). Candidates: mask pixels with a surface point (and a fine segment > 0 if fine_seg_path), one
    pixel per lift vertex (the first in row-major order). Each pick's single-source Dijkstra is also its table row (columns = pix_v
    by node, as the default table). Returns coords [n, 2] (row, col), table [n, M] float32."""
    ok = has[rows, cols].copy()
    if fine_seg_path:
        fs = torch.load(fine_seg_path, map_location='cpu'); fs = fs.numpy() if torch.is_tensor(fs) else np.asarray(fs)
        ok &= fs[rows, cols] > 0
    cand = np.nonzero(ok)[0]                                                    # indices into rows/cols
    cv, first = np.unique(pix_v[nodes[cand]], return_index=True); cand = cand[first]   # one pixel per vertex
    if len(cand) < n:   # a lift with few vertices on the mask (horse 134575, 2026-12-06): every candidate is a centre, so the instance still counts
        print(f'--centers fps: only {len(cand)} candidate vertices for {n} centres -> using all {len(cand)}')
        n = len(cand)
    rng = np.random.RandomState(seed)
    d0 = scipy.sparse.csgraph.dijkstra(G, directed=False, indices=int(cv[rng.randint(len(cv))]))
    pick = int(np.argmax(d0[cv])); mind = np.full(len(cv), np.inf); chosen, T = [], []
    for k in range(n):
        d = scipy.sparse.csgraph.dijkstra(G, directed=False, indices=int(cv[pick]))
        chosen.append(pick); T.append(d[pix_v].astype(np.float32)); mind = np.minimum(mind, d[cv]); mind[chosen] = -1
        pick = int(np.argmax(mind))
    ch = cand[np.array(chosen)]
    return np.stack([rows[ch], cols[ch]], 1), np.stack(T)


def edge_graph(V, F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    n = len(V)
    return scipy.sparse.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lift_path', required=True); ap.add_argument('--table_2d', required=True); ap.add_argument('--out_path', required=True)
    ap.add_argument('--target_faces', type=int, default=200000, help='decimated mesh size (~100 k vertices)')
    ap.add_argument('--pix_map', default='nearest', choices=['nearest', 'triangle', 'splat'], help='pixel -> decimated vertex: nearest = the vertex '
                    'nearest (3D) to the ray hit on the full mesh; triangle = of the triangle the ray hits on the decimated mesh (raycast_pix_vertex); '
                    "splat = nearest to lift.py's splatted vertex (the 2026-10-27 full run)")
    ap.add_argument('--gt_path', default=None, help='for the check figure: rows from the centres nearest the GT points')
    ap.add_argument('--check_png', default=None)
    ap.add_argument('--centers', default='table_2d', choices=['table_2d', 'fps', 'random'],
                    help="table_2d = the 2D table's centres (uniform over pixels); fps (Tal, 2026-11-30) = the same number of centres by geodesic "
                         "farthest-point sampling on the lift (evenly spread over the 3D surface), among mask pixels with a surface point and a "
                         "fine segment; the table's coords are replaced -> train with --centers_from_table. random (Tal, 2026-12-20) = the same "
                         "number of centres uniform at random over visible mask pixels whose ray hits the lift (no fine segment, no amodal pixels)")
    ap.add_argument('--fine_seg_path', default=None, help='--centers fps: only pixels with a fine segment > 0 (as sample_center_pixels)')
    ap.add_argument('--fps_seed', type=int, default=0)
    ap.add_argument('--fps_n', type=int, default=None, help='--centers fps: number of centres (default = the 2D table\'s count; Tal 2026-12-10: more centres test)')
    a = ap.parse_args()
    t0 = time.time()
    lift = torch.load(a.lift_path, map_location='cpu')
    t2 = torch.load(a.table_2d, map_location='cpu')
    safe = t2['geodesic_safe_mask'].numpy().astype(bool)
    p2n = t2['pixel_to_node'].numpy() if torch.is_tensor(t2['pixel_to_node']) else np.asarray(t2['pixel_to_node'])
    coords = t2['coords'].numpy() if torch.is_tensor(t2['coords']) else np.asarray(t2['coords'])
    H, W = safe.shape
    assert lift['pix_vertex'].shape == (H, W), (lift['pix_vertex'].shape, safe.shape)

    # every safe-mask pixel -> a surface point (pixels with no surface point borrow the nearest pixel that has one)
    PP, has = pix_points(lift, H, W, splat=a.pix_map == 'splat')
    print(f'[lifted] ray cast: mask pixels {int(safe.sum())}, without a surface point {int((safe & ~has).sum())} '
          f'(filled from the nearest one)', flush=True)

    V0, F0 = lift['vertices'].numpy(), lift['faces'].numpy()
    V, F = decimate(V0, F0, a.target_faces)
    G = edge_graph(V, F)
    ncomp, lab = scipy.sparse.csgraph.connected_components(G, directed=False)
    big = np.bincount(lab).argmax()
    keep = np.nonzero(lab == big)[0]
    print(f'[lifted] decimated {len(V0)} -> {len(V)} vertices, {len(F)} faces; {ncomp} components, largest {len(keep)} vertices '
          f'[{time.time() - t0:.0f} s]', flush=True)
    rows, cols = np.nonzero(safe)
    nodes = p2n[rows, cols]
    assert (nodes >= 0).all() and len(np.unique(nodes)) == len(nodes)
    pix_v = np.empty(len(rows), np.int64)
    if a.pix_map == 'triangle':
        pv, hit = raycast_pix_vertex(lift, V, F[lab[F[:, 0]] == big], H, W)
        print(f'[lifted] ray cast on the decimated largest component: missed by {int((safe & ~hit).sum())} mask pixels', flush=True)
        pix_v[nodes] = pv[rows, cols]; cen_v = pv[coords[:, 0], coords[:, 1]]; has = hit
    else:
        tree = cKDTree(V[keep])
        _, nn = tree.query(PP[rows, cols]); pix_v[nodes] = keep[nn]                    # column n -> decimated vertex
        _, cn = tree.query(PP[coords[:, 0], coords[:, 1]]); cen_v = keep[cn]           # centre i -> decimated vertex
    snap = np.linalg.norm(PP[rows, cols] - V[pix_v[nodes]], axis=1)
    print(f'[lifted] pixel -> decimated vertex snap distance: median {np.median(snap):.4f}, max {snap.max():.4f} (mesh extent '
          f'{np.ptp(V, 0).max():.3f})', flush=True)

    if a.centers == 'fps':
        coords, table = fps_centres(G, pix_v, nodes, rows, cols, safe, has, a.fps_n or len(coords), a.fine_seg_path, a.fps_seed)
        table = torch.from_numpy(table)
        print(f'[lifted] --centers fps: {len(coords)} centres by geodesic farthest-point sampling on the lift [{time.time() - t0:.0f} s]', flush=True)
    elif a.centers == 'random':
        ok = has[rows, cols]                                                    # visible (table) pixels with a ray hit on the lift
        cand = np.nonzero(ok)[0]; n = min(a.fps_n or len(coords), len(cand))
        ch = np.sort(np.random.RandomState(a.fps_seed).choice(cand, n, replace=False))
        coords = np.stack([rows[ch], cols[ch]], 1)
        uc, inv = np.unique(pix_v[nodes[ch]], return_inverse=True)
        table = torch.from_numpy(dijkstra_cols(G, uc, pix_v)[inv])
        print(f'[lifted] --centers random: {n} centres from {len(cand)} visible pixels with a ray hit [{time.time() - t0:.0f} s]', flush=True)
    else:
        uc, inv = np.unique(cen_v, return_inverse=True)
        D = dijkstra_cols(G, uc, pix_v)                                             # [unique centres, M]
        table = torch.from_numpy(D[inv])                                            # [2048, M]
    assert torch.isfinite(table).all(), 'a pixel landed off the largest component'
    print(f'[lifted] table {tuple(table.shape)} [{time.time() - t0:.0f} s]', flush=True)

    # diameter between mask-pixel vertices (double sweep, as true_diameter_2d does over visible pixels)
    pset = np.unique(pix_v); src = pset[0]; diam = 0.0
    for _ in range(4):
        d = scipy.sparse.csgraph.dijkstra(G, directed=False, indices=src)[pset]
        far = pset[int(np.argmax(d))]
        if d.max() <= diam + 1e-9:
            break
        diam, src = float(d.max()), far
    print(f'[lifted] diameter (visible-to-visible, double sweep) {diam:.5f}; 2D table diameter {t2.get("true_diameter_2d")}', flush=True)

    out = dict(t2)
    if a.centers in ('fps', 'random'):
        out.update({'coords': torch.from_numpy(coords.astype(np.int64)), 'center_mode': a.centers + '_lift', 'num_center_pixels': int(len(coords))})
    out.update({'table': table, 'diagonal': float(table.max()), 'true_diameter_2d': diam,
                'lifted': {'lift_path': os.path.abspath(a.lift_path), 'table_2d': os.path.abspath(a.table_2d),
                           'target_faces': a.target_faces, 'pix_map': {'nearest': 'raycast', 'triangle': 'raycast_triangle', 'splat': 'splat'}[a.pix_map], 'decimated_vertices': int(len(V)), 'largest_component_vertices': int(len(keep)),
                           'graph': 'edge-graph Dijkstra on the decimated lifted mesh'}})
    torch.save(out, a.out_path)
    # the "red" pixels (Tal, 2026-11-24, horse 170401): in the mask, no surface point -> their vertex is borrowed from the nearest
    # pixel. <out>_miss.pth [H, W] bool for train_relational_loss.py --drop_pixels_mask_path (dropped as centres and as neighbours)
    torch.save(torch.from_numpy(safe & ~has), os.path.splitext(a.out_path)[0] + '_miss.pth')
    meta = os.path.splitext(a.out_path)[0] + '_meta.json'
    json.dump({'diagonal': float(table.max()), 'true_diameter_2d': diam, 'num_centers': int(table.shape[0]),
               'num_mask_pixels': int(table.shape[1]), 'table_path': a.out_path, 'lifted_from': os.path.abspath(a.lift_path)},
              open(meta, 'w'), indent=1)
    print(f'[lifted] saved {a.out_path} (+ {os.path.basename(meta)}) [{time.time() - t0:.0f} s]', flush=True)

    if a.check_png:
        # rows of both tables from the centres nearest a few pixels (GT points if given), each normalised by its own diameter
        from PIL import Image
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        if a.gt_path:
            gt = torch.load(a.gt_path, map_location='cpu')
            pts = list(zip(gt['rows'].tolist(), gt['cols'].tolist()))
        else:
            pts = [tuple(coords[i]) for i in np.linspace(0, len(coords) - 1, 3).astype(int)]
        d2 = float(t2.get('true_diameter_2d') or t2['diagonal'])
        fig, ax = plt.subplots(2, len(pts), figsize=(3.2 * len(pts), 6.4))
        ax = np.atleast_2d(ax).reshape(2, len(pts))
        for k, (r, c) in enumerate(pts):
            i = int(np.argmin((coords[:, 0] - r) ** 2 + (coords[:, 1] - c) ** 2))
            for j, (tab, dd, name) in enumerate([(t2['table'], d2, '2D'), (table, diam, 'lifted 3D')]):
                img = np.full((H, W), np.nan); img[rows, cols] = tab[i].numpy()[nodes] / dd
                ax[j, k].imshow(img, cmap='turbo', vmin=0, vmax=1); ax[j, k].plot(coords[i, 1], coords[i, 0], 'w*', ms=12)
                ax[j, k].set_title(f'{name}: from pt {k + 1}'); ax[j, k].axis('off')
        plt.tight_layout(); plt.savefig(a.check_png, dpi=90)
        print(f'[lifted] check figure {a.check_png}', flush=True)


if __name__ == '__main__':
    main()
