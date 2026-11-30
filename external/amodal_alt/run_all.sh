#!/bin/bash
# Other amodal models vs pix2gestalt on occluded instances (Tal, 2026-11-29): amodal image -> Pixal3D lift only (no training).
# Instances: /workspace/newm/amalt/ids.tsv (<class> <id>). Per instance /workspace/newm/amalt/<class>_lvis<id>/ holds the run-crop photo + mask,
# the 1024 input, both models' samples; RGBA -> /workspace/newm/amalt/rgba/<class>_lvis<id>_am<model>_rgba.png; lifts -> geom_full/<class>_lvis<id>_am<model>_lift.pth
# (pix2gestalt's are the existing <class>_lvis<id>_amodal_lift.pth). Models live on the container's local disk (install.sh).
set -uo pipefail
O=/workspace/newm/amalt; G=/workspace/pixal3d_out/geom_full; R=/workspace/disc/data/densepose_lvis; X=/workspace/disc/external/amodal_alt
# AMIDS / AMJOBS: other instance list and jobs file; MODELS: which models (default "qwen syn")
IDF=${AMIDS:-$O/ids.tsv}; J=${AMJOBS:-$O/jobs.tsv}; MODELS=${MODELS:-qwen syn}
mkdir -p $O/rgba; : > $J
while read c i; do echo -e "$O/${c}_lvis$i\tlvis$i\t$c" >> $J; done < $IDF
if [ -z "${LIFT_ONLY:-}" ]; then
cd /workspace/disc && source env/activate.sh >/dev/null 2>&1
while read c i; do
  run=$R/runs_${c}_poly; [ $c = bear ] && run=$R/runs_full_poly
  d=$O/${c}_lvis$i; mkdir -p $d; cp -n $run/lvis$i/lvis$i.png $run/lvis$i/lvis${i}_mask.pth $d/
  [ -f $d/lvis${i}_amodal_input_1024.npz ] || python analysis/prep_amodal_input.py --ann_id $i --class_name $c --out_dir $d --res 1024 --suffix _1024 > $d/prep.log 2>&1 || echo "PREP FAIL $c $i"
done < $IDF
echo PREP DONE
export HF_HOME=/root/amalt/hf
[[ " $MODELS " == *" qwen "* ]] && /root/amalt/env/bin/python $X/run_qwen.py --jobs $J
if [[ " $MODELS " == *" syn "* ]]; then
  [ -z "${AMNOWAIT:-}" ] && until grep -qE 'AMALT INSTALL DONE|rror' /workspace/logs/amalt_install.log; do sleep 30; done
  ( cd /root/amalt/SynergyAmodal && /root/amalt/synenv/bin/python $X/run_syn.py --jobs $J )
fi
unset HF_HOME
fi
L=(); T=()
while IFS=$'\t' read d t c; do for m in $MODELS; do
  out=$O/rgba/${c}_${t}_am${m}_rgba.png
  [ -f $d/${t}_amodal_samples_$m.npz ] || continue
  [ -f $out ] || [ -n "${LIFT_ONLY:-}" ] || python analysis/make_amodal_rgba.py --run_dir $d --tag $t --input_suffix _1024 --samples_suffix _$m --out_png $out > $d/rgba_$m.log 2>&1
  [ -f $out ] && { [ -f $G/${c}_${t}_am${m}_lift.pth ] || { L+=($out); T+=(${c}_${t}_am$m); }; }
done; done < $J
echo "RGBA DONE, ${#L[@]} to lift"
if [ ${#L[@]} -gt 0 ] && [ -z "${SKIP_LIFT:-}" ]; then   # the Pixal3D venv needs the pixal3d-env2 image: SKIP_LIFT=1 on other workspaces, then LIFT_ONLY=1 there
  cd /workspace/pixal3d_repo && source /workspace/envs/pixal3d/bin/activate
  HF_HUB_OFFLINE=1 HF_HOME=/workspace/.cache/huggingface python /workspace/disc/external/pixal3d/lift.py --images ${L[@]} --tags ${T[@]} --out_dir $G/raw --low_vram
  # AMRMRAW=1: drop the raw lift once its remeshed copy exists (PVC space, full runs)
  for t in ${T[@]}; do python /workspace/disc/external/pixal3d/remesh_lift.py --lifts $G/raw/${t}_lift.pth --out_dir $G || echo "REMESH FAIL $t"
    [ -n "${AMRMRAW:-}" ] && [ -f $G/${t}_lift.pth ] && rm -f $G/raw/${t}_lift.pth $G/raw/${t}_lift_check.png; done
fi
echo AMALT ALL DONE
