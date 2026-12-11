"""Deform the canonical template (demo/shic/shapes/<class>.obj) onto a Pixal3D lift with SemGeo-Gen's CPA registration, then
ray-cast every pixel onto the DEFORMED template -> a template vertex per pixel with no training (Tal, 2026-12-11).

CPA code: SemGeo-Gen (Amoyal, Ifergane, Freifeld, NeurIPS 2026), github.com/BGU-CS-VIL/SemGeo-Gen, used as is: its CPATransform
(control grid, Delaunay tets, barycentric displacement, smoothness) and its register_cpa (symmetric Chamfer). The only addition is
--chamfer weighted: the same CPATransform, Chamfer with the lift->template direction weighted (every lift point must be covered).

Alignment before CPA (SemGeo-Gen assumes coarse rotation alignment):
  scan   rotations scanned (no reflections), best symmetric Chamfer, then a few similarity-ICP steps -- uses nothing of our model
  main / zs   similarity (Umeyama) from our pixel -> template vertex map (pix_vertex npz) vs the pixel's lift point

Outputs <out>.npz: deformed vertices (lift frame), pix_vertex [H, W] on the deformed template, hit mask, IoU vs the amodal mask,
GT errors (heat geodesics normalised to 228, as eval_lvis_ours.py).
"""
import argparse, importlib.util, os, sys, time
import numpy as np, torch, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_lifted_geodesic_table as B

ap = argparse.ArgumentParser()
ap.add_argument('--lift', required=True)
ap.add_argument('--obj', default='demo/shic/shapes/horse.obj')
ap.add_argument('--mask', required=True, help='amodal mask .pth [H, W] (IoU reference, as the lift\'s own iou)')
ap.add_argument('--gt', required=True)
ap.add_argument('--geo228', default='data/densepose_lvis/eval_shic_horse/horse_heat_geodesics_228.npy')
ap.add_argument('--pixmap', default=None, help='npz with our pixel -> template vertex maps (keys main, zs) for --align main|zs')
ap.add_argument('--align', default='scan', choices=['scan', 'main', 'zs'])
ap.add_argument('--chamfer', default='sym', choices=['sym', 'weighted'])
ap.add_argument('--w_lift', type=float, default=3.0, help='--chamfer weighted: weight of the lift -> template term')
ap.add_argument('--grid', type=int, default=6)
ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--n_target', type=int, default=8000)
ap.add_argument('--semgeo', default=os.path.expanduser('~/Projects/ext/SemGeo-Gen'))
ap.add_argument('--out', required=True)
a = ap.parse_args()
t0 = time.time()

spec = importlib.util.spec_from_file_location('semgeo_registration', os.path.join(a.semgeo, 'semgeo', 'registration.py'))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

lift = torch.load(a.lift, map_location='cpu'); LV = lift['vertices'].numpy().astype(np.float64); LF = lift['faces'].numpy()
H, W = lift['pix_vertex'].shape
tm = trimesh.load(a.obj, process=False); TV = np.asarray(tm.vertices, np.float64); TF = np.asarray(tm.faces)
mask = np.asarray(torch.load(a.mask, map_location='cpu')).astype(bool)
g = torch.load(a.gt, map_location='cpu'); gr, gc, gv = g['rows'].numpy(), g['cols'].numpy(), g['vertex'].numpy()
G = np.load(a.geo228, mmap_mode='r')
rng = np.random.RandomState(0)

lm = trimesh.Trimesh(LV, LF, process=False)
P = np.asarray(trimesh.sample.sample_surface(lm, a.n_target, seed=0)[0])
c_l = P.mean(0); s_l = np.linalg.norm(P - c_l, axis=1).max()
Pn = (P - c_l) / s_l                                                            # lift, unit sphere
Tn0 = (TV - TV.mean(0)) / np.linalg.norm(TV - TV.mean(0), axis=1).max()        # template, unit sphere


def chamfer_np(X, Y):
    return cKDTree(Y).query(X)[0].mean() + cKDTree(X).query(Y)[0].mean()


def umeyama(X, Y):                                                              # Y ~ s R X + t
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rm = U @ D @ Vt; s = (S * np.diag(D)).sum() / (Xc ** 2).sum(1).mean(); return s, Rm, my - s * Rm @ mx


def icp(X, Y, n=30):                                                            # similarity ICP, X template -> Y lift
    tree = cKDTree(Y)
    for _ in range(n):
        _, j = tree.query(X); s, Rm, t = umeyama(X, Y[j]); X = s * X @ Rm.T + t
    return X


sub_t = Tn0[rng.choice(len(Tn0), 1500, replace=False)]; sub_l = Pn[rng.choice(len(Pn), 1500, replace=False)]
if a.align == 'scan':
    rots = Rotation.random(2000, random_state=0).as_matrix()
    sc = np.array([chamfer_np(sub_t @ Rm.T, sub_l) for Rm in rots]); best = np.argsort(sc)[:10]
    cands = []
    for b in best:                                                              # refine the 10 best, keep the best refined
        X = icp(Tn0 @ rots[b].T, Pn); cands.append((chamfer_np(X[::3], Pn[::3]), b, X))
    cd, b, Tn = min(cands, key=lambda c: c[0]); print(f'[scan] best of 2000 rotations: chamfer {sc[b]:.4f} -> after ICP {cd:.4f}', flush=True)
else:
    pm = np.load(a.pixmap)[a.align]                                             # [H, W] template vertex per pixel (our model)
    ok = mask & (lift['pix_vertex'].numpy() >= 0)
    lp = LV[lift['pix_vertex'].numpy()[ok]]; lp = (lp - c_l) / s_l
    tv = Tn0[pm[ok]]
    best = None
    for _ in range(500):                                                        # RANSAC similarity on pixel pairs
        k = rng.choice(len(tv), 4, replace=False); s, Rm, t = umeyama(tv[k], lp[k])
        inl = np.linalg.norm(s * tv @ Rm.T + t - lp, axis=1) < 0.1
        if best is None or inl.sum() > best[0]: best = (inl.sum(), inl)
    s, Rm, t = umeyama(tv[best[1]], lp[best[1]]); Tn = s * Tn0 @ Rm.T + t
    print(f'[{a.align}] similarity from {best[0]}/{len(tv)} inlier pixels; chamfer {chamfer_np(Tn[::3], Pn[::3]):.4f}', flush=True)
    Tn = icp(Tn, Pn, 10); print(f'[{a.align}] after ICP chamfer {chamfer_np(Tn[::3], Pn[::3]):.4f}', flush=True)

# ---- CPA (SemGeo-Gen), template vertices = the source points
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if a.chamfer == 'sym':
    Dn = R.register_cpa(Tn.astype(np.float32), Pn.astype(np.float32), grid_resolution=a.grid, num_iters=a.iters, device=dev)
else:
    model = R.CPATransform(Tn.astype(np.float32), a.grid, 0.15).to(dev); tgt = torch.from_numpy(Pn).float().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, 5e-5)
    one = lambda x, y: torch.cat([((x[i:i + 2048, None] - y[None]) ** 2).sum(-1).min(1).values for i in range(0, len(x), 2048)]).mean()
    bl, bs, ni = 1e9, None, 0
    for it in range(a.iters):
        opt.zero_grad(); X = model(); loss = one(X, tgt) + a.w_lift * one(tgt, X) + 0.3 * model.smoothness_loss(); loss.backward(); opt.step(); sched.step()
        if loss.item() < bl: bl, ni, bs = loss.item(), 0, {k: v.clone() for k, v in model.state_dict().items()}
        else: ni += 1
        if ni > 150: break
    model.load_state_dict(bs)
    with torch.no_grad(): Dn = model().cpu().numpy()
D = Dn.astype(np.float64) * s_l + c_l                                           # back to the lift frame
A0 = Tn * s_l + c_l
print(f'[cpa] chamfer (unit sphere) aligned {chamfer_np(Tn[::3], Pn[::3]):.4f} -> deformed {chamfer_np(Dn[::3], Pn[::3]):.4f} [{time.time() - t0:.0f} s]', flush=True)

# ---- every pixel -> deformed template (the same ray cast as the lift tables)
res = {}
for nm, V in (('aligned', A0), ('deformed', D)):
    pv, hit = B.raycast_pix_vertex(lift, V, TF, H, W)
    iou = (hit & mask).sum() / (hit | mask).sum()
    err = [float(G[pv[r, c], v]) for r, c, v in zip(gr, gc, gv)]
    res[nm] = (pv, hit, iou, err); print(f'[{nm}] IoU vs amodal mask {iou:.3f} (lift {lift.get("iou", float("nan")):.3f}); GT errors {np.round(err, 1)}', flush=True)
np.savez_compressed(a.out, deformed=D, aligned=A0, faces=TF, pv=res['deformed'][0], hit=res['deformed'][1], iou=res['deformed'][2],
                    err=res['deformed'][3], pv_aligned=res['aligned'][0], hit_aligned=res['aligned'][1], iou_aligned=res['aligned'][2],
                    err_aligned=res['aligned'][3], lift_iou=lift.get('iou', np.nan), args=str(vars(a)))
print(f'saved {a.out} [{time.time() - t0:.0f} s]')
