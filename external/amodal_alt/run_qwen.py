"""Amodal completion with Qwen-Image-Edit-2511 (+ lightx2v Lightning 8-step LoRA), same input / output format as pix2gestalt
(scripts/run_amodal_lift_one.sh): reads <dir>/<tag>_amodal_input_1024.npz (analysis/prep_amodal_input.py --res 1024 --suffix _1024),
writes <dir>/<tag>_amodal_samples_qwen.npz {preds (1,R,R,3) uint8, amodal (1,R,R) bool}. The mask is RMBG-2.0 on the output (the model is
asked for the whole animal on white). Env: /root/amalt/env (external/amodal_alt/install.sh).
    python run_qwen.py --jobs jobs.tsv     (lines: <amodal dir> <tag> <class>)
The target is shown by dimming everything outside its visible mask (Qwen has no mask input)."""
import argparse, os, time, numpy as np, torch
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('--jobs', required=True); ap.add_argument('--steps', type=int, default=8)
ap.add_argument('--rmbg_cache', default='/workspace/.cache/huggingface/hub'); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args(); jobs = [l.split() for l in open(a.jobs) if l.strip()]
PROMPT = ('The {c} that is not dimmed is partly hidden behind other things (people, animals, fences, objects) or cut by the image edge. '
          'Show this one complete {c} alone on a plain pure white background. Remove everything else. Reconstruct its hidden body parts '
          'realistically. Keep exactly the same position, size, pose and camera viewpoint, and keep its visible parts unchanged.')
from diffusers import QwenImageEditPlusPipeline
need = [j for j in jobs if not os.path.exists(f'{j[0]}/{j[1]}_qwen_out.png')]
pipe = None if not need else QwenImageEditPlusPipeline.from_pretrained('Qwen/Qwen-Image-Edit-2511', torch_dtype=torch.bfloat16)
if pipe is not None:
  pipe.load_lora_weights('lightx2v/Qwen-Image-Edit-2511-Lightning', weight_name='Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors')
  pipe.fuse_lora(); pipe.unload_lora_weights()
  from diffusers.hooks import apply_group_offloading
  pipe.transformer.enable_group_offload(onload_device='cuda', offload_device='cpu', offload_type='leaf_level', use_stream=True)
  apply_group_offloading(pipe.text_encoder, onload_device='cuda', offload_device='cpu', offload_type='leaf_level', use_stream=True)
  pipe.vae.to('cuda')
out = {}
for d, t, c in jobs:
    f = f'{d}/{t}_amodal_samples_qwen.npz'
    if os.path.exists(f): continue
    g = np.load(f'{d}/{t}_amodal_input_1024.npz'); im, m = g['image'], g['mask'] > 127; R = im.shape[0]
    if os.path.exists(f'{d}/{t}_qwen_out.png'):   # generated already (e.g. the mask step failed): only the mask is redone
        out[(d, t)] = np.asarray(Image.open(f'{d}/{t}_qwen_out.png').convert('RGB').resize((R, R), Image.LANCZOS)); continue
    x = np.where(m[..., None], im, (im * 0.35 + 128 * 0.65)).astype(np.uint8); t0 = time.time()
    r = pipe(image=[Image.fromarray(x)], prompt=PROMPT.format(c=c), negative_prompt=' ', num_inference_steps=a.steps, true_cfg_scale=1.0,
             height=R, width=R, generator=torch.Generator('cuda').manual_seed(a.seed)).images[0]
    out[(d, t)] = np.asarray(r.convert('RGB').resize((R, R), Image.LANCZOS)); Image.fromarray(x).save(f'{d}/{t}_qwen_in.png'); r.save(f'{d}/{t}_qwen_out.png')
    print(t, f'{time.time() - t0:.0f} s', flush=True)
del pipe; torch.cuda.empty_cache()
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
rm = AutoModelForImageSegmentation.from_pretrained('briaai/RMBG-2.0', trust_remote_code=True, cache_dir=a.rmbg_cache).cuda().eval()
tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
for (d, t), rgb in out.items():
    with torch.no_grad(): p = rm(tf(Image.fromarray(rgb))[None].cuda())[-1].sigmoid()[0, 0].cpu().numpy()
    am = np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize(rgb.shape[1::-1], Image.BILINEAR)) > 127
    np.savez_compressed(f'{d}/{t}_amodal_samples_qwen.npz', preds=rgb[None], amodal=am[None]); print(t, 'mask', int(am.sum()), flush=True)
print('QWEN AMODAL DONE')
