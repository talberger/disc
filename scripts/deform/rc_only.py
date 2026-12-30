"""Ray cast + GT eval for a deform_part_rc2.py --no_rc output (same code as the end of deform_part_rc2.py, --rc part). Tal 12-30."""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import build_lifted_geodesic_table as B
ap = argparse.ArgumentParser(); ap.add_argument('--npz', required=True); ap.add_argument('--lift', required=True); ap.add_argument('--mask', required=True)
ap.add_argument('--gt', required=True); ap.add_argument('--geo228', required=True); a = ap.parse_args()
Z = dict(np.load(a.npz)); lift = torch.load(a.lift, map_location='cpu'); H, W = lift['pix_vertex'].shape
mask = np.asarray(torch.load(a.mask, map_location='cpu')).astype(bool); g = torch.load(a.gt, map_location='cpu')
gr, gc, gv = g['rows'].numpy(), g['cols'].numpy(), g['vertex'].numpy(); G = np.load(a.geo228, mmap_mode='r'); TF = Z['faces']; Fm = Z['Smask'][TF].all(1)
for nm, V in (('aligned', Z['aligned']), ('deformed', Z['deformed'])):
    pv, hit = B.raycast_pix_vertex(lift, V, TF[Fm], H, W); iou = (hit & mask).sum() / (hit | mask).sum()
    err = [float(G[pv[r, c], v]) for r, c, v in zip(gr, gc, gv)]; sfx = '' if nm == 'deformed' else '_aligned'
    Z['pv' + sfx], Z['hit' + sfx], Z['iou' + sfx], Z['err' + sfx] = pv, hit, iou, err
    print(f'[{nm}] IoU vs amodal mask {iou:.3f} (lift {lift.get("iou", float("nan")):.3f}); GT errors {np.round(err, 1)}', flush=True)
Z['lift_iou'] = lift.get('iou', np.nan); np.savez_compressed(a.npz, **Z); print('saved', a.npz)
