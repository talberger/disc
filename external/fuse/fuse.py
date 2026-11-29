# method 3 on one instance: Pixal3D (amodal) gives pixel -> 3D point; SAM 3D is aligned onto it by similarity ICP; each pixel snaps to the
# nearest aligned SAM 3D vertex (dropped if too far). Disc env.  python fuse.py <class> <id> [thr_frac]
import sys, os, numpy as np, torch, trimesh
sys.path.insert(0, '/workspace/disc/analysis'); sys.path.insert(0, '/workspace/disc/external/sam3d')
from build_lifted_geodesic_table import pix_rays, cast
from to_lift import RGL, DIST
from scipy.spatial import cKDTree
from PIL import Image
c, i = sys.argv[1], sys.argv[2]; thr_f = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
R = f'/workspace/disc/data/densepose_lvis/runs_{c}_poly/lvis{i}'; G = f'/workspace/pixal3d_out/geom_full/{c}_lvis{i}_'; O = '/workspace/newm/fuse'; os.makedirs(O, exist_ok=True)
mask = torch.load(f'{R}/lvis{i}_mask.pth').numpy().astype(bool); H, W = mask.shape
img = np.asarray(Image.open(f'{R}/lvis{i}.png').convert('RGB').resize((W, H))) / 255.0
P = torch.load(G + 'amodal_lift.pth'); S = torch.load(G + 'sam3db2_lift.pth')
Vp, Fp = P['vertices'].numpy().astype(np.float64), P['faces'].numpy(); Vs, Fs = S['vertices'].numpy().astype(np.float64), S['faces'].numpy()
def sil(L, V, F):
    o, dw, zc = pix_rays(L, H, W); th, pid = cast(V, F, o, dw); ok = np.isfinite(th); hit = ok.reshape(H, W)
    X = np.full((H * W, 3), np.nan); X[ok] = o + th[ok, None] * dw[ok]
    return hit, X.reshape(H, W, 3), np.where(ok, th * zc, np.inf).reshape(H, W), float((hit & mask).sum() / (hit | mask).sum())
def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my; U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: E[2, 2] = -1
    Rm = U @ E @ Vt; s = np.trace(np.diag(D) @ E) / Xc.var(0).sum(); return s, Rm, my - s * Rm @ mx
hp, Xp, Dp, iou_p = sil(P, Vp, Fp); hs, Xs, Ds, iou_s = sil(S, Vs, Fs)
A = trimesh.Trimesh(Vp, Fp, process=False).sample(30000); B0 = trimesh.Trimesh(Vs, Fs, process=False).sample(30000)
def icp(s, Rm, t, n=60):
    for it in range(n):
        B = s * B0 @ Rm.T + t; d, j = cKDTree(B).query(A); k = d <= np.quantile(d, 0.8); s, Rm, t = umeyama(B0[j[k]], A[k])
    return s, Rm, t
both = (hp & hs & mask).reshape(-1); X1, X2 = Xs.reshape(-1, 3)[both], Xp.reshape(-1, 3)[both]; k = np.ones(len(X1), bool)
for it in range(10):   # same pixel -> same point: trimmed similarity on the per-pixel visible hits of the two meshes
    s, Rm, t = umeyama(X1[k], X2[k]); r = np.linalg.norm(s * X1 @ Rm.T + t - X2, axis=1); k = r <= np.quantile(r, 0.8)
cands = {'pixel': (s, Rm, t), 'pixel+icp': icp(s, Rm, t), 'centroid+icp': icp(1.0, np.eye(3), A.mean(0) - B0.mean(0))}
ext = float(np.ptp(Vp, 0).max()); thr = thr_f * ext; m = hp & mask; best = None
for nm, (s, Rm, t) in cands.items():
    Va = s * Vs @ Rm.T + t; d = cKDTree(Va).query(Xp[m])[0]; kept = float((d < thr).sum() / mask.sum())
    print(f'align {nm}: scale {s:.3f}, kept {kept:.3f}, snap median {np.median(d)/ext:.4f} x extent', flush=True)
    if best is None or kept > best[0]: best = (kept, nm, s, Rm, t)
_, nm, s, Rm, t = best; err = nm; Va = s * Vs @ Rm.T + t; print('chosen', nm, flush=True)
ha, Xa, Da, iou_a = sil(P, Va, Fs)
d, vid = cKDTree(Va).query(Xp[m]); keep = np.zeros((H, W), bool); keep[m] = d < thr
pv = -np.ones((H, W), np.int64); pv[m] = np.where(d < thr, vid, -1); pd = np.where(keep, Dp, np.inf)
cov = float(keep.sum() / mask.sum())
out = dict(P); out.update(vertices=torch.from_numpy(Va.astype(np.float32)), faces=torch.from_numpy(Fs), pix_vertex=torch.from_numpy(pv),
    pix_depth=torch.from_numpy(pd.astype(np.float32)), iou=cov, coverage=cov, source='fused_pixal_sam3d', icp=dict(scale=s, R=Rm, t=t, rms=err, thr=thr))
torch.save(out, G + 'fused_lift.pth')
print(f'IOU pixal {iou_p:.3f} | sam3d {iou_s:.3f} | sam3d aligned (pixal camera) {iou_a:.3f} | fused: mask pixels kept {cov:.3f} '
      f'(dropped {int((m & ~keep).sum())}, no pixal hit {int((mask & ~hp).sum())}), thr {thr:.4f} = {thr_f} x extent; snap dist median {np.median(d)/ext:.4f} x extent', flush=True)
def ply(V, F, pts, col, name):   # camera view: back to glTF camera axes (MeshLab looks down -z); photo colours near mapped points, grey elsewhere
    Gc = (V - np.array([0.0, -DIST, 0])) @ RGL; C = np.full((len(V), 3), 0.75)
    if len(pts): dd, jj = cKDTree(pts).query(V); n = dd < 0.012 * ext; C[n] = col[jj[n]]
    trimesh.Trimesh(Gc, F, vertex_colors=np.c_[(C * 255).astype(np.uint8), np.full(len(V), 255, np.uint8)], process=False).export(f'{O}/{c}_lvis{i}_{name}.ply')
ply(Vp, Fp, Xp[m], img[m], 'pixal_amodal'); ply(Vs, Fs, Xs[hs & mask], img[hs & mask], 'sam3d'); ply(Va, Fs, Va[pv[keep]], img[keep], 'fused')
np.savez_compressed(f'{O}/{c}_lvis{i}_sil.npz', mask=mask, hp=hp, hs=hs, ha=ha, keep=keep, img=img.astype(np.float16), iou=np.array([iou_p, iou_s, iou_a, cov]))
print('FUSE DONE')
