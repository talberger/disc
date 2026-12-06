"""Amodal completion with SynergyAmodal (ACMMM 2025; imlixinyang/SynergyAmodal, app.py's deocclude_button_click without the gradio / ZIM
part: our visible mask is the modal mask), same output format as run_qwen.py: <dir>/<tag>_amodal_samples_syn.npz.
Env: /root/amalt/synenv, run from the SynergyAmodal clone (ldm.ckpt, vae.ckpt there).   python run_syn.py --jobs jobs.tsv"""
import argparse, os, sys, time, numpy as np, torch, torch.nn.functional as F
from omegaconf import OmegaConf
sys.path.insert(0, os.getcwd())
from utils import move_to, crop_and_resize, put_back
ap = argparse.ArgumentParser(); ap.add_argument('--jobs', required=True); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--caption', default='', help='{c} = the class. Default EMPTY (Tal, 2026-12-06: the method must not depend on text)')
ap.add_argument('--cfg_text', type=float, default=0.0, help='0 = text off: noise = image-conditioned prediction with the empty prompt '
                '(trainer_deocclusion_pseudo.inference_ddim). The 12-01..12-06 full run used the old defaults caption "a {c}", cfg_text 1')
ap.add_argument('--cfg_image', type=float, default=1.0); ap.add_argument('--erode', type=int, default=1, help="app.py's erode_kernel_size: the visible mask is eroded by this kernel (1 = none)")
ap.add_argument('--strength', type=float, default=1.0); ap.add_argument('--suffix', default='syn', help='samples -> <tag>_amodal_samples_<suffix>.npz')
ap.add_argument('--input_suffix', default='_1024', help="reads <tag>_amodal_input<input_suffix>.npz (prep_amodal_input.py --suffix; e.g. a wider --margin)")
ap.add_argument('--pad', type=float, default=0.0, help='white margin added on each side, as a fraction of max(H, W), so an animal that fills the crop '
                'has background around it; the output is cut back to the original crop (the padded RGBA is kept as preds_pad / amodal_pad)')
a = ap.parse_args(); jobs = [l.split() for l in open(a.jobs) if l.strip()]; dev = 'cuda'
from trainer_deocclusion_pseudo import InpaintingTrainer
from trainer_deocclusion_pseudo_decoder import RGBADecoderTrainer
opt = OmegaConf.load('configs/inpainter_ours_pseudo.yaml')
system = InpaintingTrainer.load_from_checkpoint('ldm.ckpt', map_location='cpu', strict=True, opt=opt)
system.model_ema.load_ema_params(system.unet); del system.model_ema; system = system.to(dev).eval()
dec = RGBADecoderTrainer.load_from_checkpoint('vae.ckpt', map_location='cpu', strict=True)
dec.model_ema.load_ema_params(dec.vae.decoder); del dec.model_ema; del dec.vae.encoder; dec = dec.to(dev).eval()
post = lambda latent, *args: (dec.vae.decode(latent).sample.sigmoid().round(),)
for d, t, c in jobs:
    f = f'{d}/{t}_amodal_samples_{a.suffix}.npz'
    if os.path.exists(f): continue
    torch.manual_seed(a.seed); g = np.load(f'{d}/{t}_amodal_input{a.input_suffix}.npz'); t0 = time.time()
    image0 = torch.from_numpy(g['image']).permute(2, 0, 1).float() / 255.; mask0 = torch.from_numpy(g['mask'] > 127).float()
    if a.erode > 1: mask0 = 1 - F.max_pool2d((1 - mask0)[None, None], a.erode, 1, a.erode // 2)[0, 0]   # app.py's dilate_opt on 1 - mask
    p = int(round(a.pad * max(image0.shape[1:]))); H0, W0 = image0.shape[1:]
    if p: image0 = F.pad(image0, (p, p, p, p), value=1.0); mask0 = F.pad(mask0, (p, p, p, p), value=0.0)
    H, W = image0.shape[1:]; s = 512 / max(H, W)
    al = F.interpolate(torch.cat([image0, mask0[None]])[None], size=(int(H * s), int(W * s)), mode='bilinear', align_corners=False)[0]
    al = F.pad(al, (0, 512 - al.shape[-1], 0, 512 - al.shape[-2]), value=0); image, mm = al.split([3, 1]); mm = (mm > 0.5).float()
    with torch.no_grad():
        ai, am = system.inference(move_to({'image': image[None], 'modal_mask': mm[None], 'caption': [a.caption.format(c=c)]}, dev), cfg_image=a.cfg_image, cfg_text=a.cfg_text, postprocess_latent=post)
        rgba = torch.cat([ai, am], 1)[0].cpu()[:, :int(H * s), :int(W * s)]; rgba = F.interpolate(rgba[None], size=(H, W), mode='bilinear', align_corners=False)[0]
        ai, am = rgba.split([3, 1]); am = (am > 0.5).float(); ai = ai * am + (1 - am)
        cr, bbox = crop_and_resize(torch.cat([image0, mask0[None], ai]), am[0], min_size=256, padding_value=0); ci, cm, cai = cr.split([3, 1, 3])
        cai2, cam2 = system.inference(move_to({'image': ci[None], 'modal_mask': (cm > 0.5).float()[None], 'caption': [a.caption.format(c=c)]}, dev), cfg_image=a.cfg_image, cfg_text=a.cfg_text,
                                      postprocess_latent=post, strength=a.strength, initial_latent=system.latent_scale_fn(system.vae.encode(cai[None].contiguous().to(dev) * 2 - 1)))
        rgba = put_back(torch.cat([cai2, cam2], 1)[0].cpu().float(), H, W, bbox)
    am = (rgba[3] > 0.5).numpy(); rgb = (rgba[:3].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8); rgb[~am] = 255
    extra = {'preds_pad': rgb[None], 'amodal_pad': am[None]} if p else {}
    if p: rgb, am = rgb[p:p + H0, p:p + W0], am[p:p + H0, p:p + W0]
    np.savez_compressed(f, preds=rgb[None], amodal=am[None], **extra); print(t, f'{time.time() - t0:.0f} s, mask {int(am.sum())} ({100 * am.mean():.0f}% of crop)', flush=True)
print('SYN AMODAL DONE')
