import sys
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
ap.add_argument("--w_t2l", type=float, default=1.0, help="weight of template -> lift (Tal 12-21)")
ap.add_argument("--part_q", type=float, default=0.8, help="share of zs pixels whose template vertices form the part (Tal 12-21: 1.0 = all, no ball)")
ap.add_argument("--scale_inl", action="store_true", help="fixed scale from the RANSAC inlier pixels, then RANSAC again (Tal 12-21)")
ap.add_argument("--align_q", type=float, default=None, help="share of zs pixels used for the alignment (default = part_q) (Tal 12-21)")
ap.add_argument("--free_scale", action="store_true", help="RANSAC also votes on the scale, clipped to [0.7, 1.4] x the spread scale (Tal 12-21)")
ap.add_argument("--icp_on", default="part", choices=["part", "core", "inl"], help="vertices of the rigid ICP after RANSAC (Tal 12-21)")
ap.add_argument("--grow", type=int, default=0, help="region growing rounds: start from RANSAC inlier vertices, grow by geodesic neighbours that came near the lift (Tal 12-22)")
ap.add_argument("--grow_r", type=float, default=5.0); ap.add_argument("--grow_d", type=float, default=0.05); ap.add_argument("--grow_iters", type=int, default=500)
ap.add_argument("--box", type=float, default=-1, help="part = template vertices inside the lift 3D bounding box (+ margin, unit sphere) after alignment (Tal 12-22)")
ap.add_argument("--lm", type=float, default=0.0, help="landmark term: RANSAC inlier pixels pull their own zs template vertex to their lift point (Tal 12-22)")
ap.add_argument("--lmfile", default=None, help="landmarks from an npz (vert, tgt_pts in the lift frame), e.g. Lepard matches, instead of the RANSAC inliers (Tal 12-24)")
ap.add_argument("--lm_ball", type=float, default=0.0, help="grow every landmark into a ball: template vertices within this radius (unit sphere) of the anchor vertex get target = anchor point + their offset (Tal 12-26)")
ap.add_argument("--freeze", type=float, default=0.0, help="keep template vertices OUTSIDE the part (box) at their aligned position (Tal 12-26)")
ap.add_argument("--lm_both", action="store_true", help="--lmfile landmarks PLUS the RANSAC inlier landmarks (Tal 12-24)")
ap.add_argument("--corr", type=float, default=0.0, help="NFR-style correspondence term: every (kept) pixel pulls its mapped template vertex to its lift point, robust Geman-McClure (Tal 12-24)")
ap.add_argument("--corr_file", default=None, help="npz with av = [H, W] template vertex per pixel and zs = [H, W] similarity (pixsim2.py output)")
ap.add_argument("--corr_q", type=float, default=1.0, help="keep the top corr_q share of pixels by similarity"); ap.add_argument("--corr_tau", type=float, default=0.1)
ap.add_argument("--ot", type=float, default=0.0, help="one-to-one (Sinkhorn OT) term between the part and the lift, so a lift region already taken cannot pull more vertices (Tal 12-22)")
ap.add_argument("--ot_eps", type=float, default=0.01)
ap.add_argument("--ndp", type=int, default=0, help="NDP deformation pyramid (Li & Harada 2022) instead of CPA: number of levels (Tal 12-23)")
ap.add_argument("--ndp_motion", default="SE3", choices=["SE3", "Sim3", "sflow"]); ap.add_argument("--ndp_iters", type=int, default=500); ap.add_argument("--ndp_k0", type=int, default=-8)
ap.add_argument("--radmesh", type=int, default=0, help="RADmesh deformation (Dinh et al. ECCV26, their deformations.py): per-vertex normal + scale -> local Procrustes -> ARAP global solve; value = iterations (Tal 12-30)")
ap.add_argument("--rm_repo", default=os.path.expanduser("~/Projects/ext/radmesh")); ap.add_argument("--rm_lr", type=float, default=0.0015); ap.add_argument("--rm_lamb", type=float, default=8.0)
ap.add_argument("--rm_c2f", default="", help="coarse -> fine like NDP: comma list of smoothing rounds per stage, e.g. 64,16,4,0; each stage = --radmesh iterations (Tal 12-31)")
ap.add_argument("--w_nrm", type=float, default=0.0, help="normal loss vs the lift (Pixel2Mesh-style): 1-|cos| between deformed template vertex normal and the normal of the nearest lift surface point (Tal 12-31)")
ap.add_argument("--w_p2pl", type=float, default=0.0, help="point-to-plane: squared distance of each box vertex to the tangent plane of its nearest lift surface point (Tal 12-31)")
ap.add_argument("--rm_smin", type=float, default=0.98); ap.add_argument("--rm_smax", type=float, default=10.0); ap.add_argument("--rm_noscale", action="store_true")
ap.add_argument("--arap", type=float, default=0.0, help="ARAP weight on template edges vs the aligned template (Tal 12-21)")
ap.add_argument('--grid', type=int, default=6)
ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--n_target', type=int, default=8000)
ap.add_argument('--semgeo', default=os.path.expanduser('~/Projects/ext/SemGeo-Gen'))
ap.add_argument('--out', required=True)
ap.add_argument("--no_rc", action="store_true", help="save deformed/aligned only, ray cast with rc_only.py (Tal 12-30)")
ap.add_argument('--partial', action='store_true')
ap.add_argument("--rc", default="part", choices=["part","margin","near","all"])
ap.add_argument("--ball", action="store_true")
ap.add_argument("--ball_q", type=float, default=0.9)
ap.add_argument("--rc_extra", type=float, default=0.0)
ap.add_argument("--conf", type=float, default=0.0)
ap.add_argument("--simmap", default=None)
ap.add_argument("--conf_mode", default="top", choices=["top", "thr", "mut"])
ap.add_argument("--conf_thr", type=float, default=0.5)
ap.add_argument("--mut_r", type=float, default=5.0)
ap.add_argument("--rc_r", type=float, default=10.0)
ap.add_argument("--rc_d", type=float, default=0.03)
ap.add_argument('--part_r', type=float, default=10.0, help='--partial: margin around the zs-covered template vertices, geodesic (228 table units)')
a = ap.parse_args()
t0 = time.time()

spec = importlib.util.spec_from_file_location('semgeo_registration', os.path.join(a.semgeo, 'semgeo', 'registration.py') if os.path.isdir(os.path.join(a.semgeo, 'semgeo')) else os.path.join(a.semgeo, 'registration.py'))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

lift = torch.load(a.lift, map_location='cpu', weights_only=False); LV = lift['vertices'].numpy().astype(np.float64); LF = lift['faces'].numpy()
H, W = lift['pix_vertex'].shape
tm = trimesh.load(a.obj, process=False); TV = np.asarray(tm.vertices, np.float64); TF = np.asarray(tm.faces)
mask = np.asarray(torch.load(a.mask, map_location='cpu', weights_only=False)).astype(bool)
g = torch.load(a.gt, map_location='cpu', weights_only=False); gr, gc, gv = g['rows'].numpy(), g['cols'].numpy(), g['vertex'].numpy()
G = np.load(a.geo228, mmap_mode='r')
rng = np.random.RandomState(0)

lm = trimesh.Trimesh(LV, LF, process=False)
P, _pfi = trimesh.sample.sample_surface(lm, a.n_target, seed=0); P = np.asarray(P); PN = np.asarray(lm.face_normals)[_pfi]   # PN: lift normal per sampled point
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


Smask = np.ones(len(Tn0), bool)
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
    ok = mask & (lift['pix_vertex'].numpy() >= 0) & (pm >= 0)
    lp = LV[lift['pix_vertex'].numpy()[ok]]; lp = (lp - c_l) / s_l
    tv = Tn0[pm[ok]]
    if a.partial:
        u, cnt = np.unique(pm[ok], return_counts=True); o_ = np.argsort(-cnt); keep = o_[:np.searchsorted(np.cumsum(cnt[o_]) / cnt.sum(), a.part_q) + 1]
        S = u[keep]; SA = u[o_[:np.searchsorted(np.cumsum(cnt[o_]) / cnt.sum(), a.align_q if a.align_q is not None else a.part_q) + 1]]
        core = np.isin(pm[ok], SA); lp, tv = lp[core], tv[core]; print(f"[align] {len(SA)} template vertices, {core.sum()} px", flush=True)
        Ss = S[rng.choice(len(S), min(len(S), 600), replace=False)] if a.part_q == 0.8 else S
        Smask = np.asarray(G[Ss]).min(0) <= a.part_r
        if a.ball:
            w = cnt[keep].astype(float); GS = np.asarray(G[S])[:, S]; c0 = S[np.argmin((GS * w[None]).sum(1))]
            dc = np.asarray(G[c0])[S]; o2 = np.argsort(dc); Rb = dc[o2][min(len(S) - 1, np.searchsorted(np.cumsum(w[o2]) / w.sum(), a.ball_q))] + a.part_r
            Smask = np.asarray(G[c0]) <= Rb; print(f"[ball] centre {c0}, radius {Rb:.1f} -> {Smask.sum()} vertices", flush=True)
        if a.conf > 0:                                                          # Tal 12-18: only the most confident zs pixels decide alignment + scale + CPA
            Z = np.load(a.simmap); sim = Z["zs"][ok]; cf = sim >= np.quantile(sim, 1 - a.conf) if a.conf_mode == "top" else (sim >= a.conf_thr if a.conf_mode == "thr" else Z["dmut"][ok] <= a.mut_r)
            if cf.sum() < 200: cf = sim >= np.sort(sim)[-200]; print("[conf] fewer than 200 px -> top 200", flush=True)
            lp, tv = (LV[lift["pix_vertex"].numpy()[ok]] - c_l) / s_l, Tn0[pm[ok]]
            lp, tv = lp[cf], tv[cf]; Smask = np.zeros(len(TV), bool); Smask[np.unique(pm[ok][cf])] = True; LPC = lp.copy()
            print(f"[conf] mode {a.conf_mode}: {cf.sum()} px -> {Smask.sum()} template vertices", flush=True)
        md = lambda X: np.median(np.linalg.norm(X - np.median(X, 0), axis=1)); s_fix = md(lp) / md(tv)
        print(f'[partial] zs covers {len(S)} template vertices -> part with margin {Smask.sum()}/{len(Smask)}; fixed scale {s_fix:.3f}', flush=True)
    best = None
    for _ in range(500):                                                        # RANSAC similarity on pixel pairs
        k = rng.choice(len(tv), 4, replace=False); s, Rm, t = umeyama(tv[k], lp[k])
        if a.partial: s = float(np.clip(s, .7 * s_fix, 1.4 * s_fix)) if a.free_scale else s_fix; t = lp[k].mean(0) - s * Rm @ tv[k].mean(0)
        inl = np.linalg.norm(s * tv @ Rm.T + t - lp, axis=1) < 0.1
        if best is None or inl.sum() > best[0]: best = (inl.sum(), inl)
    if a.partial and a.scale_inl:                                               # Tal 12-21: scale from the inliers only, RANSAC again
        s_fix = md(lp[best[1]]) / md(tv[best[1]]); print(f"[scale_inl] {best[0]} inliers -> fixed scale {s_fix:.3f}", flush=True); best = None
        for _ in range(500):
            k = rng.choice(len(tv), 4, replace=False); s, Rm, t = umeyama(tv[k], lp[k]); s = s_fix; t = lp[k].mean(0) - s * Rm @ tv[k].mean(0)
            inl = np.linalg.norm(s * tv @ Rm.T + t - lp, axis=1) < 0.1
            if best is None or inl.sum() > best[0]: best = (inl.sum(), inl)
    s, Rm, t = umeyama(tv[best[1]], lp[best[1]])
    if a.partial: s = float(np.clip(s, .7 * s_fix, 1.4 * s_fix)) if a.free_scale else s_fix; t = lp[best[1]].mean(0) - s * Rm @ tv[best[1]].mean(0); print(f"[scale] {s:.3f} (spread {s_fix:.3f})", flush=True)
    Tn = s * Tn0 @ Rm.T + t
    print(f'[{a.align}] similarity from {best[0]}/{len(tv)} inlier pixels; chamfer {chamfer_np(Tn[::3], Pn[::3]):.4f}', flush=True)
    if a.partial:                                                                # rigid ICP of the part only, applied to all
        tree = cKDTree(Pn)
        if a.icp_on == "core": Sicp = np.asarray(G[SA]).min(0) <= a.part_r
        elif a.icp_on == "inl": Sicp = np.zeros(len(TV), bool); Sicp[np.unique(pm[ok][core][best[1]])] = True
        else: Sicp = Smask
        print(f"[icp] on {a.icp_on}: {Sicp.sum()} vertices", flush=True)
        for _ in range(10):
            _, j = tree.query(Tn[Sicp]); _s, Rm, _t = umeyama(Tn[Sicp], Pn[j]); mx = Tn[Sicp].mean(0); Tn = (Tn - mx) @ Rm.T + Pn[j].mean(0)
    else:
        Tn = icp(Tn, Pn, 10)
    print(f'[{a.align}] after ICP chamfer {chamfer_np(Tn[::3], Pn[::3]):.4f}', flush=True)

# ---- CPA (SemGeo-Gen), template vertices = the source points
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if a.chamfer == 'sym':
    Dn = R.register_cpa(Tn.astype(np.float32), Pn.astype(np.float32), grid_resolution=a.grid, num_iters=a.iters, device=dev)
else:
    Sm_t = torch.from_numpy(Smask).to(dev)
    model = R.CPATransform(Tn.astype(np.float32), a.grid, 0.15).to(dev); tgt = torch.from_numpy(LPC if a.conf > 0 else Pn).float().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, 5e-5)
    one = lambda x, y: torch.cat([((x[i:i + 2048, None] - y[None]) ** 2).sum(-1).min(1).values for i in range(0, len(x), 2048)]).mean()
    # ARAP (Tal 12-21): every template edge keeps its aligned shape up to a per-vertex rotation (local SVD step, no grad)
    Ed = np.unique(np.sort(np.concatenate([TF[:, [0, 1]], TF[:, [1, 2]], TF[:, [2, 0]]]), 1), axis=0); Ed = np.concatenate([Ed, Ed[:, ::-1]])
    ei, ej = torch.from_numpy(Ed[:, 0]).to(dev), torch.from_numpy(Ed[:, 1]).to(dev); X0 = torch.from_numpy(Tn).float().to(dev); E0 = X0[ej] - X0[ei]
    def arap(X):
        E = X[ej] - X[ei]
        with torch.no_grad():
            S = torch.zeros(len(X0), 3, 3, device=dev).index_add_(0, ei, E0[:, :, None] * E[:, None, :])
            U, _, Vt = torch.linalg.svd(S); Rr = Vt.transpose(1, 2) @ U.transpose(1, 2)
            d = torch.det(Rr) < 0; Vt[d, 2] *= -1; Rr = Vt.transpose(1, 2) @ U.transpose(1, 2)
        return ((E - (Rr[ei] @ E0[:, :, None])[..., 0]) ** 2).sum(1).mean()
    if a.lm > 0 and a.lmfile:
        _L = np.load(a.lmfile); lm_v = torch.from_numpy(_L["vert"]).long().to(dev); lm_p = torch.from_numpy((_L["tgt_pts"] - c_l) / s_l).float().to(dev); print(f"[lm] from {a.lmfile}: {len(lm_v)} landmarks", flush=True)
        if a.lm_both:
            _v = torch.from_numpy(pm[ok][core][best[1]]).long().to(dev); _p = torch.from_numpy(lp[best[1]]).float().to(dev)
            w_ext = float(len(_v)) / len(lm_v)                                    # each Lepard landmark weighs as much as all RANSAC pixels together / n
            lm_v = torch.cat([lm_v.repeat(int(max(1, round(w_ext)))), _v]); lm_p = torch.cat([lm_p.repeat(int(max(1, round(w_ext))), 1), _p]); print(f"[lm] + RANSAC inliers: {len(_v)} px; Lepard repeated x{int(max(1, round(w_ext)))} -> {len(lm_v)} terms", flush=True)
    elif a.lm > 0:
        lm_v = torch.from_numpy(pm[ok][core][best[1]]).long().to(dev); lm_p = torch.from_numpy(lp[best[1]]).float().to(dev); print(f"[lm] {len(lm_v)} landmark pixels, {len(np.unique(pm[ok][core][best[1]]))} vertices", flush=True)
    if a.lm > 0 and a.lm_ball > 0:                                              # Tal 12-26: ball around every anchor, local rigid translation
        _u, _inv = torch.unique(lm_v, return_inverse=True)
        _pu = torch.zeros(len(_u), 3, device=dev).index_add_(0, _inv, lm_p) / torch.bincount(_inv, minlength=len(_u))[:, None].float()
        _D = torch.cdist(X0[_u], X0); _ai, _nv = torch.nonzero(_D < a.lm_ball, as_tuple=True)
        lm_v = _nv; lm_p = _pu[_ai] + (X0[_nv] - X0[_u[_ai]]); print(f"[lm] ball {a.lm_ball}: {len(_u)} anchor vertices -> {len(lm_v)} terms, {torch.unique(_nv).numel()} vertices", flush=True)
    ot_t = tgt[torch.randperm(len(tgt), generator=torch.Generator().manual_seed(0))[:4000].to(dev)] if a.ot > 0 else None
    def sinkhorn(x, y, eps, n=60):
        C = ((x[:, None] - y[None]) ** 2).sum(-1); la = torch.full((len(x),), -np.log(len(x)), device=dev); lb = torch.full((len(y),), -np.log(len(y)), device=dev)
        f = torch.zeros(len(x), device=dev); g = torch.zeros(len(y), device=dev)
        with torch.no_grad():
            for _ in range(n):
                f = -eps * torch.logsumexp((g[None] - C) / eps + lb[None], 1); g = -eps * torch.logsumexp((f[:, None] - C) / eps + la[:, None], 0)
            P = torch.exp((f[:, None] + g[None] - C) / eps + la[:, None] + lb[None])
        return (P * C).sum()
    if a.corr > 0:
        _C = np.load(a.corr_file)
        if "pts" in _C.files:                                                   # Tal 12-24: lift points with their own template vertex (renders of the lift)
            _sim = _C["sim"]; _av = _C["av"]; _lp = (_C["pts"] - c_l) / s_l
        else:
            _sim = _C["zs"][ok]; _av = _C["av"][ok]; _lp = lp
        _k = (_av >= 0) & (_sim >= np.quantile(_sim[_av >= 0], 1 - a.corr_q))
        cv_t = torch.from_numpy(_av[_k]).long().to(dev); cp_t = torch.from_numpy(_lp[_k]).float().to(dev)
        print(f"[corr] {a.corr_file}: {_k.sum()} / {len(_k)} px (top {a.corr_q}), {np.unique(_av[_k]).size} vertices, tau {a.corr_tau}", flush=True)
    def extra(X, Xs):
        e = 0.0
        if a.corr > 0: _d = ((X[cv_t] - cp_t) ** 2).sum(1); e = e + a.corr * (_d / (_d + a.corr_tau ** 2)).mean()
        if a.lm > 0: e = e + a.lm * ((X[lm_v] - lm_p) ** 2).sum(1).mean()
        if a.freeze > 0: _o = torch.from_numpy(~Smask).to(dev); e = e + a.freeze * ((X[_o] - X0[_o]) ** 2).sum(1).mean()
        if a.ot > 0: e = e + a.ot * sinkhorn(Xs, ot_t, a.ot_eps)
        return e
    def optimise(n_it):
        global Smask
        Sm_t = torch.from_numpy(Smask).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_it, 5e-5)
        bl, bs, ni = 1e9, None, 0
        for it in range(n_it):
            opt.zero_grad(); X = model(); Xs = X[Sm_t]; loss = a.w_t2l * one(Xs, tgt) + a.w_lift * one(tgt, Xs) + 0.3 * model.smoothness_loss() + (a.arap * arap(X) if a.arap > 0 else 0.0) + extra(X, Xs); loss.backward(); opt.step(); sched.step()
            if loss.item() < bl: bl, ni, bs = loss.item(), 0, {k: v.clone() for k, v in model.state_dict().items()}
            else: ni += 1
            if ni > 150: break
        model.load_state_dict(bs)

    if a.box >= 0:                                                              # Tal 12-22: lift bounding box after alignment
        lo, hi = Pn.min(0) - a.box, Pn.max(0) + a.box; Smask = ((Tn >= lo) & (Tn <= hi)).all(1); print(f"[box] margin {a.box}: {Smask.sum()} vertices", flush=True)
    if a.grow > 0:                                                              # Tal 12-22: region growing from the RANSAC inlier vertices
        Smask = np.zeros(len(TV), bool); Smask[np.unique(pm[ok][core][best[1]])] = True; print(f"[grow] start {Smask.sum()} vertices", flush=True)
        ptree = cKDTree(Pn)
        for rnd in range(a.grow):
            optimise(a.grow_iters)
            with torch.no_grad(): Xc = model().cpu().numpy()
            nb = np.asarray(G[np.where(Smask)[0]]).min(0) <= a.grow_r; near = ptree.query(Xc)[0] < a.grow_d
            new = nb & near & ~Smask; Smask |= new; print(f"[grow] round {rnd}: +{new.sum()} -> {Smask.sum()}", flush=True)
            if new.sum() == 0: break
    if a.ndp > 0:                                                               # Tal 12-23: NDP (github.com/rabbityl/DeformationPyramid, their code)
        sys.path.insert(0, '/data500/ndp/repo'); from model.nets import Deformation_Pyramid; sys.path.pop(0)
        torch.manual_seed(0); NDP = Deformation_Pyramid(depth=3, width=128, device=dev, k0=a.ndp_k0, m=a.ndp, nonrigidity_est=False, rotation_format='euler', motion=a.ndp_motion)
        Sm_t = torch.from_numpy(Smask).to(dev); Xc = torch.from_numpy(Tn).float().to(dev)
        for level in range(NDP.n_hierarchy):
            NDP.gradient_setup(optimized_level=level); opt = torch.optim.Adam(NDP.pyramid[level].parameters(), lr=0.01); prev, bc = 1e6, 0
            for it in range(a.ndp_iters):
                Xw, _ = NDP.warp(Xc, max_level=level, min_level=level); Xs = Xw[Sm_t]
                loss = a.w_t2l * one(Xs, tgt) + a.w_lift * one(tgt, Xs) + (a.arap * arap(Xw) if a.arap > 0 else 0.0) + extra(Xw, Xs)
                if loss.item() < 1e-4: break
                if abs(prev - loss.item()) < prev * 0.001: bc += 1
                if bc >= 15: break
                prev = loss.item(); opt.zero_grad(); loss.backward(); opt.step()
            Xc = Xw.detach(); print(f"[ndp] level {level}: {it + 1} iters, loss {loss.item():.5f}", flush=True)
        Dn = Xc.cpu().numpy()
    elif a.radmesh > 0:                                                         # Tal 12-30: RADmesh representation, our chamfer instead of their text loss
        sys.path.insert(0, a.rm_repo); from radmesh import deformations as RD; from radmesh.pytorch3d.structures import Meshes as PM; sys.path.pop(0)
        pm3 = PM(verts=[torch.from_numpy(Tn).float().to(dev)], faces=[torch.from_numpy(TF).long().to(dev)])
        sel = torch.from_numpy(Smask).to(dev)                                           # only box vertices get a transform; outside = identity
        pin = (~sel) if a.freeze > 0 else None                                  # freeze = pin outside-box vertices in the solve (hard)
        solv = RD.SparseLaplaciansSolvers.from_meshes(pm3, verts_pinmask_each_mesh=[pin], ensure_each_connected_component_has_at_least_1_pinned_vertex="vertex_0", compute_njfpoisson_rhs_lefts=False)
        clamp = RD.ApplyScaleAfterProcrustes_ClampAppliedScale_Settings(mode="leaky", target="coord", min=a.rm_smin, max=a.rm_smax, leaky_slope=0.001)
        pcfg = RD.Procrustes_Settings(lamb=a.rm_lamb, normalize_target_normals=True, apply_scale_after_procrustes=None if a.rm_noscale else RD.ApplyScaleAfterProcrustes_Settings(mode="coord456", clamp=clamp))
        qty = "verts_normals" if a.rm_noscale else "verts_normals_and_scale"
        q = RD.QuantityBeingOptimized.init_according_to_cfg(pm3, qty, RD.ProcrustesInitsForQuantityInit(pcfg, solv, "spokes_and_rims_mine", None))
        post = None if a.freeze > 0 else "recenter_only"
        def rm_solve():
            inp = RD.calc_inputs_to_solve_for_deformation_according_to_cfg(pm3, q, sel, [(None, None)])
            return RD.calc_deformed_verts_solution_according_to_cfg(pm3, "arap", "spokes_and_rims_mine", post, solv, inp)[0][0]
        # coarse -> fine (Tal 12-31): the optimised per-vertex quantity is averaged over mesh neighbours n times before the solve; fewer rounds each stage
        Ei = torch.from_numpy(np.concatenate([Ed[:, 0], np.arange(len(TV))])).long(); Ej = torch.from_numpy(np.concatenate([Ed[:, 1], np.arange(len(TV))])).long()
        deg = torch.bincount(Ei, minlength=len(TV)).float()
        Aop = torch.sparse_coo_tensor(torch.stack([Ei, Ej]), 1.0 / deg[Ei], (len(TV), len(TV))).coalesce().to(dev)
        def smooth(T, n):
            for _ in range(n): T = torch.sparse.mm(Aop, T)
            return T
        stages = [int(x) for x in a.rm_c2f.split(",")] if a.rm_c2f else [0]
        nrm_w = a.w_nrm; PN_t = torch.from_numpy(PN).float().to(dev); tgt_cpu = tgt
        def vnormals(X):
            fn = torch.cross(X[TF_t[:, 1]] - X[TF_t[:, 0]], X[TF_t[:, 2]] - X[TF_t[:, 0]], dim=1)
            vn = torch.zeros_like(X).index_add_(0, TF_t.reshape(-1), fn.repeat_interleave(3, 0)); return torch.nn.functional.normalize(vn, dim=1)
        TF_t = torch.from_numpy(TF).long().to(dev)
        def nrm_loss(X):
            Xs = X[sel]; vn = vnormals(X)[sel]
            with torch.no_grad(): j = torch.cat([torch.cdist(Xs[i:i + 2048], tgt_cpu).argmin(1) for i in range(0, len(Xs), 2048)])
            return (1 - (vn * PN_t[j]).sum(1).abs()).mean()
        def p2pl_loss(X):
            Xs = X[sel]
            with torch.no_grad(): j = torch.cat([torch.cdist(Xs[i:i + 2048], tgt_cpu).argmin(1) for i in range(0, len(Xs), 2048)])
            return (((Xs - tgt_cpu[j]) * PN_t[j]).sum(1) ** 2).mean()
        base = q.tensor.detach().clone()
        for si, ns in enumerate(stages):
            q_s = torch.zeros_like(base, requires_grad=True)                     # residual on top of the baked quantity of earlier stages
            opt = torch.optim.Adam([q_s], lr=a.rm_lr, betas=(0.95, 0.999)); best_l, best_r = 1e9, q_s.detach().clone()
            for it in range(a.radmesh):
                q.tensor = base + smooth(q_s, ns); X = rm_solve(); Xs = X[sel]
                loss = (a.w_t2l * one(Xs, tgt) if a.w_t2l > 0 else 0.0) + (a.w_lift * one(tgt, Xs) if a.w_lift > 0 else 0.0) + (a.arap * arap(X) if a.arap > 0 else 0.0) + extra(X, Xs) + (nrm_w * nrm_loss(X) if nrm_w > 0 else 0.0) + (a.w_p2pl * p2pl_loss(X) if a.w_p2pl > 0 else 0.0)
                if loss.item() < best_l: best_l, best_r = loss.item(), q_s.detach().clone()
                opt.zero_grad(); loss.backward(); opt.step()
                if it % 100 == 0: print(f"[radmesh] stage {si} (smooth {ns}) it {it}: loss {loss.item():.5f}" + ("" if a.rm_noscale else f", scale {q.tensor[sel, 3:].min().item():.2f}-{q.tensor[sel, 3:].max().item():.2f}"), flush=True)
            with torch.no_grad(): base = base + smooth(best_r, ns)
            print(f"[radmesh] stage {si} done: best loss {best_l:.5f}", flush=True)
        with torch.no_grad(): q.tensor = base; Dn = rm_solve().cpu().numpy()
        print(f"[radmesh] best loss {best_l:.5f}; max move outside box {np.abs(Dn[~Smask] - Tn[~Smask]).max() if (~Smask).any() else 0:.2e}", flush=True)
    else:
        optimise(a.iters)
        with torch.no_grad(): Dn = model().cpu().numpy()
D = Dn.astype(np.float64) * s_l + c_l                                           # back to the lift frame
A0 = Tn * s_l + c_l
print(f'[cpa] chamfer (unit sphere) aligned {chamfer_np(Tn[::3], Pn[::3]):.4f} -> deformed {chamfer_np(Dn[::3], Pn[::3]):.4f} [{time.time() - t0:.0f} s]', flush=True)

if a.no_rc:                                                                      # Tal 12-30: RADmesh venv has no open3d -> ray cast later with rc_only.py
    np.savez_compressed(a.out, deformed=D, aligned=A0, faces=TF, Smask=Smask if a.partial else np.ones(len(TV), bool), args=str(vars(a))); print(f"saved (no ray cast) {a.out}"); sys.exit(0)
# ---- every pixel -> deformed template (the same ray cast as the lift tables)
res = {}
for nm, V in (('aligned', A0), ('deformed', D)):
    if a.partial and a.rc == "margin": Fm = (np.asarray(G[Ss]).min(0) <= a.rc_r)[TF].all(1)
    elif a.partial and a.rc == "near":
        from scipy.spatial import cKDTree; dl = cKDTree(LV).query(V)[0] / np.linalg.norm(np.ptp(LV, 0)); Fm = (dl < a.rc_d)[TF].all(1)
    elif a.partial and a.ball and a.rc_extra > 0: Fm = (np.asarray(G[c0]) <= Rb + a.rc_extra)[TF].all(1)
    elif a.partial and a.rc == "all": Fm = np.ones(len(TF), bool)
    elif a.partial: Fm = Smask[TF].all(1)
    else: Fm = np.ones(len(TF), bool)
    print(f"[raycast {a.rc}] {nm}: {Fm.sum()}/{len(TF)} faces", flush=True)
    pv, hit = B.raycast_pix_vertex(lift, V, TF[Fm], H, W)
    iou = (hit & mask).sum() / (hit | mask).sum()
    err = [float(G[pv[r, c], v]) for r, c, v in zip(gr, gc, gv)]
    res[nm] = (pv, hit, iou, err); print(f'[{nm}] IoU vs amodal mask {iou:.3f} (lift {lift.get("iou", float("nan")):.3f}); GT errors {np.round(err, 1)}', flush=True)
np.savez_compressed(a.out, deformed=D, aligned=A0, faces=TF, pv=res['deformed'][0], hit=res['deformed'][1], iou=res['deformed'][2],
                    err=res['deformed'][3], pv_aligned=res['aligned'][0], hit_aligned=res['aligned'][1], iou_aligned=res['aligned'][2],
                    err_aligned=res['aligned'][3], lift_iou=lift.get('iou', np.nan), args=str(vars(a)), Smask=Smask if a.partial else np.ones(len(TV), bool))
print(f'saved {a.out} [{time.time() - t0:.0f} s]')
