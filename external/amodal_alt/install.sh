# Alternative amodal models on the container's LOCAL disk (/root/amalt; lost on preemption): Qwen-Image-Edit-2511 (+ Lightning 8-step LoRA) and SynergyAmodal
set -e
export MAMBA_ROOT_PREFIX=/root/amalt/mamba HF_HOME=/root/amalt/hf HF_HUB_ENABLE_HF_TRANSFER=1
MM=/workspace/bin/micromamba; mkdir -p /root/amalt; cd /root/amalt
[ -d env ] || $MM create -y -p /root/amalt/env -c conda-forge python=3.11 git
P=/root/amalt/env/bin/python
$P -m pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
$P -m pip install -q "diffusers>=0.36" "transformers>=4.57,<5" accelerate safetensors peft hf_transfer sentencepiece pillow scipy huggingface_hub kornia timm
$P -c "import diffusers, torch; from diffusers import QwenImageEditPlusPipeline; print('diffusers', diffusers.__version__, torch.cuda.is_available())"
$P -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen-Image-Edit-2511'); s('lightx2v/Qwen-Image-Edit-2511-Lightning', allow_patterns=['Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors'])"
echo QWEN READY
[ -d SynergyAmodal ] || git clone -q https://github.com/imlixinyang/SynergyAmodal.git
$MM create -y -p /root/amalt/synenv -c conda-forge python=3.10 git >/dev/null
S=/root/amalt/synenv/bin/python
$S -m pip install -q torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu118
$S -m pip install -q accelerate==1.0.1 addict==2.4.0 diffusers==0.31.0 easydict omegaconf==2.3.0 numpy==1.26.4 pytorch_lightning==2.5.0 transformers==4.45.0 huggingface_hub==0.25.2 opencv-python-headless pillow
cd SynergyAmodal && sed -i 's#stabilityai/stable-diffusion-2-inpainting#sd2-community/stable-diffusion-2-inpainting#' trainer_deocclusion_pseudo.py trainer_deocclusion_pseudo_decoder.py
[ -f ldm.ckpt ] || wget -q "https://huggingface.co/cloudyfall/DeoccAnything/resolve/main/ldm_ckpt_dir/epoch%3D8-step%3D58000.ckpt?download=true" -O ldm.ckpt
[ -f vae.ckpt ] || wget -q "https://huggingface.co/cloudyfall/DeoccAnything/resolve/main/vae_ckpt_dir/epoch%3D5-step%3D100000.ckpt?download=true" -O vae.ckpt
$S -c "from huggingface_hub import snapshot_download as s; s('sd2-community/stable-diffusion-2-inpainting', allow_patterns=['*.json','*.txt','unet/diffusion_pytorch_model.safetensors','vae/diffusion_pytorch_model.safetensors','text_encoder/model.safetensors','tokenizer/*'])"
echo SYN READY
echo AMALT INSTALL DONE
