#!/bin/bash
# Stage 1 with the RAY-CAST pixel -> mesh mapping (Tal, 2026-11-08): lift.py's vertex splat maps some front pixels to the bear's back
# (171627 rep 3 -> x3, analysis/lifted_pixel_vertex_check.py); build_lifted_geodesic_table.py now ray casts instead.
# Per bear and per arm of ARMS (name=lift suffix, default "lifted_ray=full"): the lifted table from $G/bear_lvis<i>_<suffix>_lift.pth,
# one stage-1 run (149 steps, learned global ellipse = the full run's stage A, train seed 0), its back-projection
# (lifted_full/lvis<i>/backproj/lvis<i>_<arm>_backproj.png); then ONE eval of every arm with zs / 2d_stage1 / lifted_stage1 (splat) of
# the full run -> lifted_full/lvis<i>/stage1_ray/eval_all.json.
# 2026-11-09 (amodal, all bears): ARMS="lifted_ray=full lifted_amodal=amodal". A lift that is a SYMLINK to an earlier arm's lift (bears whose
# full-run lift already came from the amodal content) is not trained again: the arm points at that arm's run.
# Features and the 2D table were deleted by the full-run cleanup: rebuilt once per bear (same commands, seed 0) and deleted again after.
# Resumable: a bear with eval_all.json and every arm's back-projection is skipped. Several workers may run at once (2026-11-09): a bear is
# locked by its worker (stage1_ray/.lock, taken over when older than 60 min = a worker that died with the workspace).
# 2026-11-11 (double shell, 151955): PIXMAP=triangle = build_lifted_geodesic_table.py --pix_map triangle (a vertex of the decimated triangle
# the ray hits, never the inner skin); give it its own OUT (e.g. OUT=stage1_tri: runs, tables, eval_all.json and backproj/ all under it).
# 2026-11-11 (other classes, scripts/run_class_short.sh): CLASS=horse|elephant with its own RUNS (inputs) and LROOT (outputs); lifts are
# $G/<class>_lvis<i>_<suffix>_lift.pth. A class without a full run has no 2d_stage1 / lifted_stage1 arm (the eval takes the arms whose
# pred_f exists) and gets its position colours here. LEAN=1 deletes every pred_f of the run after the eval (~90 MB per arm and alpha; the LoRA delta lora_state.pth stays).
# ZSBP=1 also back-projects the zero-shot (phase 1) features, $B/lvis<i>_zs_backproj.png (a class without a full run has none).
# 2026-11-15 (6111: splat vs raycast x no amodal vs amodal in ONE run): an arm may name its own mapping, name=suffix@pixmap
# (nearest | triangle | splat = lift.py's vertex splat, the 2026-10-27 full run), e.g. ARMS="full_splat=full@splat amodal_tri=amodal@triangle".
# 2026-11-16 (horse 147192, where each leg's pixels go zs -> trained): KEEP=1 keeps the per-pixel correspondences ($B/soft_<arm>/) and the
# features + 2D table (deleted otherwise).
# 2026-11-17 (147192: alpha 1 keeps the hind legs apart, alpha 0.5 merges them): XALPHA="1" also exports and evaluates these
# read-time alphas (arm <arm>_a<alpha>); the back-projection stays alpha 0.5. LORA_RANK (default 4) = --lora_w_rank (give it its own OUT).
# 2026-11-18: LORA_TALPHA (default 1) = the alpha of W + alpha * BA during training (--lora_w_train_alpha); give it its own OUT and
# put it in XALPHA to read the run at the alpha it was trained with.
# 2026-11-24 (Tal): with XALPHA set, ONLY those alphas are exported and evaluated (0.5 was always added before; shelved).
# 2026-11-22: BPALPHA (default: the first XALPHA, else 0.5) = the read-time alpha of the back-projection; the main recipe reads at 1 (BPALPHA=1 XALPHA="1").
# 2026-11-24: DROPMISS=1 = the lift's mask pixels with no surface point ("red") are never a center, a neighbour or a cycle
#   return pixel (train_relational_loss.py --drop_pixels_mask_path; same centers and table otherwise). Tal, horse 170401.
# 2026-12-13 (107510): HINGE=<w> [HINGETAU=<t>] = phase2 --near_hinge_weight / --near_hinge_tau (penalise near pairs mapped beyond tau).
# 2026-12-13 (107510): GNMULR=<k> = near ellipses step k x the mu Adam step (phase2 --gn_near_mu_lr_mult).
# 2026-12-13 (107510): TEMP=<T> = training softmax temperature (default 0.01; eval keeps 0.01).
# 2026-12-13 (107510): DROPC=i,j,.. = phase2 --drop_centers (table centres switched off).
# 2026-12-12 (107510): SELFDISP=<w> = phase2 --self_disp_weight (each pixel's own top-K spread on the template).
# 2026-11-17 (6462): FLIPW=<w> adds the flip-consistency term (phase2 --flip_weight; flipped-crop features built once).
# Usage: IDS="171627 186446 32412 109595" [ARMS="lifted_ray=full lifted_amodal=amodal"] [PIXMAP=triangle OUT=stage1_tri] bash scripts/run_stage1_raycast.sh
set -euo pipefail
source "${DISC_ROOT:-/workspace/disc}/env/activate.sh"; cd $DISC_ROOT
R=data/densepose_lvis; G=/workspace/pixal3d_out/geom_full; ARMS=${ARMS:-lifted_ray=full}
PIXMAP=${PIXMAP:-nearest}; OUT=${OUT:-stage1_ray}
CLASS=${CLASS:-bear}; RUNS=${RUNS:-$R/runs_full_poly}; LROOT=${LROOT:-$R/lifted_full}; LEAN=${LEAN:-0}; ZSBP=${ZSBP:-0}; KEEP=${KEEP:-0}; XALPHA=${XALPHA:-}; LORA_RANK=${LORA_RANK:-4}; LORA_TALPHA=${LORA_TALPHA:-1}; LORA_L2=${LORA_L2:-0}; BPALPHA=${BPALPHA:-${XALPHA:-0.5}}; FLIPW=${FLIPW:-0}; DROPMISS=${DROPMISS:-0}
ALPHAS=${XALPHA:-0.5}; A0=${ALPHAS%% *}   # exported + evaluated alphas: XALPHA if set (arms <arm>_a<x>), else 0.5 alone (arm <arm>)
arms() { local x n; for x in $ALPHAS; do n=$1; [ -z "$XALPHA" ] || n=${1}_a$x; EV+=(--arm $n=$2/alpha/alpha$x/pred_f.pth); done; }
OBJ=./demo/shic/shapes/$CLASS.obj; NAME=shic_$CLASS; P1=./experiments/shic_$CLASS/encoder_dfd_crossview_phase1
GEO3D=./experiments/shic_$CLASS/geodesic_tables/shic_${CLASS}_geo_table_3d.pth; GEO228=$R/eval_shic_$CLASS/${CLASS}_heat_geodesics_228.npy
CHK=demo/shic/colored_mesh/${CLASS}_mesh_checker16_uv_color.pth
[ $CLASS = bear ] && CHK=demo/shic/colored_mesh/bear_shic_normalized_mesh_checker16_uv_color.pth
t() { local s=$(date +%s); "$@"; echo "[time] $(( $(date +%s) - s )) s : $1 $2"; }
backproj() {   # $1 = arm, $2 = its pred_f -> $B/lvis<i>_<arm>_backproj.png (the instance's variables are the loop's)
  mkdir -p $B/soft_$1
  python analysis/run_in_one_process.py \
    analysis/color_mesh_from_soft_mapping.py --mask_path $d/${tag}_mask.pth --img_path $d/$tag.png --save_dir $B/soft_$1 \
      --features_path $F --vertex_features_path $2 --obj_path $OBJ --name $NAME \
      --color_mode position --color_path $B/lvis${i}_position_color.png --k_vertices_per_pixel 10 --temperature 0.01 --- \
    analysis/color_image_from_knn.py --mask_path $d/${tag}_mask.pth --knn_dir $B/soft_$1 \
      --knn_path $B/soft_$1/${tag}_mask_soft_snap_correspondence.pth --vertex_colors_path $CHK \
      --source_image_path $d/$tag.png --k 1 --save_dir $B --output_path $B/lvis${i}_$1_backproj.png --no_side_by_side >> $B/log.txt 2>&1 \
    || echo "lvis$i backproj $1 FAILED"
  [ $KEEP = 1 ] || rm -rf $B/soft_$1
}
for i in ${IDS:?}; do
  d=$RUNS/lvis$i; L=$LROOT/lvis$i; O=$L/$OUT; B=$L/backproj; [ $OUT = stage1_ray ] || B=$O/backproj; mkdir -p $O $B; tag=lvis$i
  T2=$d/${tag}_mask_geo_table_2d_seed0.pth; F=$d/${tag}_pix_sdsquare_fuse16.pth
  # PRIVFEAT=1 (2026-11-30): this run's own features + 2D table under $O, so runs of other OUTs on the same instance at the same time
  # cannot delete them under it (LEAN/KEEP=0 removes $T2 $F at the end of each instance)
  [ "${PRIVFEAT:-0}" = 1 ] && { T2=$O/${tag}_mask_geo_table_2d_seed0.pth; F=$O/${tag}_pix_sdsquare_fuse16.pth; }
  # CACHE=1 (Tal, 2026-12-05): features, 2D table and lifted table built ONCE per instance under $L/cache/ and kept, shared by every
  # OUT. The lifted table's name carries what it depends on (lift file path + size + mtime, pixmap, centres), so a changed lift builds
  # a new one. If the table-building CODE changes, delete $L/cache by hand. Run one instance's arms in ONE worker (no lock on the cache).
  # CACHEROOT=<dir> puts the cache under <dir>/<class>/lvis<i> instead (e.g. the 500G PVC; ~2.5-3.5 GB per instance, 2026-12-05)
  # SEED=<s> (Tal, 2026-12-10, horse 84341 fragility test): the CENTRE seed (2D table); train seed stays 0 (a train seed != 0 fails the phase-1 reload gate: the encoder is rebuilt after torch.manual_seed(train_seed)); needs CACHE=1
  [ -n "${SEED:-}" ] && [ "${CACHE:-0}" != 1 ] && { echo 'SEED needs CACHE=1'; exit 1; }
  CACHE=${CACHE:-0}; [ $CACHE = 1 ] && { C=${CACHEROOT:+$CACHEROOT/$CLASS/$tag}; C=${C:-$L/cache}; mkdir -p $C; T2=$C/${tag}_mask_geo_table_2d_seed${SEED:-0}.pth; F=$C/${tag}_pix_sdsquare_fuse16.pth; }
  # split-mask bears: the full run's amodal mask is the geodesic domain of the 2D table AND of the training (as run_lvis_worker.py /
  # run_lifted_instance.sh); without it the training stops at "segment 1 has no out-of-segment pixel" (7107, 206034; 2026-11-09)
  AMODAL=(); [ -f $d/${tag}_amodal_mask.pth ] && AMODAL=(--geodesic_domain_mask_path $d/${tag}_amodal_mask.pth)
  done_all=1; for a in $ARMS; do [ -f $B/lvis${i}_${a%%=*}_backproj.png ] || done_all=0; done
  [ $done_all = 1 ] && [ -f $O/eval_all.json ] && { echo "lvis$i: done, skipped"; continue; }
  if ! mkdir $O/.lock 2>/dev/null; then
    [ -n "$(find $O/.lock -maxdepth 0 -mmin +60)" ] || { echo "lvis$i: locked by another worker, skipped"; continue; }
    echo "lvis$i: stale lock taken over"
  fi
  trap "rmdir $O/.lock 2>/dev/null" EXIT
  echo "##### $tag #####"
  if [ ! -f $B/lvis${i}_position_color.png ]; then                      # the back-projection's colours: the full run's, else made here
    if [ -f $L/backproj/lvis${i}_position_color.png ]; then cp $L/backproj/lvis${i}_position_color.png $B/
    else python analysis/pixel_coloring.py --img_path $d/$tag.png --mask_path $d/${tag}_mask.pth --mode position --save_dir $B \
        --output_path $B/lvis${i}_position_color.png > $B/log.txt 2>&1; fi
  fi
  [ -f $F ] || t python analysis/extract_dino_sd_features.py --img_path $d/$tag.png --save_dir $d --output_path $F --sd_frame square_pad --cpu_postprocess > $O/features.log 2>&1
  [ -f $O/meta_2d_fullrun.json ] || [ ! -f $d/${tag}_mask_geo_table_2d_seed0_meta.json ] || cp $d/${tag}_mask_geo_table_2d_seed0_meta.json $O/meta_2d_fullrun.json
  [ -f $T2 ] || t python analysis/build_geodesic_tables.py --obj_path $OBJ --name $NAME --skip_3d --object_mask_path $d/${tag}_mask.pth \
      --fine_seg_path $d/${tag}_fine_segments.pth ${AMODAL[@]+"${AMODAL[@]}"} --num_center_pixels 2048 --seed ${SEED:-0} --true_diameter --out_dir $(dirname $T2) > $O/table2d.log 2>&1
  NSEG=$(python -c "import torch; print(int((torch.unique(torch.as_tensor(torch.load('$d/${tag}_fine_segments.pth'))) > 0).sum()))")
  if [ $NSEG -eq 1 ]; then NB=(--num_neighbors_in_segment 16 --num_neighbors_out_segment 0 --switch_nin 16 --switch_nout 0)
  else NB=(--num_neighbors_in_segment 8 --num_neighbors_out_segment 8 --switch_nin 16 --switch_nout 0); fi
  # MUSCOPE=center_band_aniso (with NEIGH=bands): 3 ellipses per centre (stage B); + MUSMOOTH=<w>: smoothness between nearby centres (stage C)
# NEIGH=bands (Tal, 2026-11-29; give it its own OUT): 6 near + 6 mid + 6 far by the lift's geodesic distance, band edges shared by all centres; no segments
  [ "${NEIGH:-segment}" = bands ] && NB=(--num_neighbors_in_segment 18 --num_neighbors_out_segment 0 --switch_nin 18 --switch_nout 0 \
      --neighbor_sampling distance_bands --band_k 6)
# RELW=<w> (2026-12-04): --relational_weight (Adam is scale-free, so this = L2 and cycle weights / w); give it its own OUT
# NEAR=<q> (Tal, 2026-12-03; with NEIGH=bands): all 18 neighbours from the near ring only, edge = quantile q of the centre->pixel distances
  [ -n "${NEAR:-}" ] && NB=(--num_neighbors_in_segment 18 --num_neighbors_out_segment 0 --switch_nin 18 --switch_nout 0 \
      --neighbor_sampling distance_bands --band_k 18 --near_only --band_quantiles $NEAR)
# GN=joint|seq (Tal, 2026-12-05; with NEAR=<q>): global term (uniform neighbours over the mask, ONE ellipse) + local term (the near
# ring, one ellipse PER CENTRE; not per segment). joint = 9 global + 9 near every step, 149 steps; seq = 149 steps of 18 global, then
# 149 of 18 near (298 steps). GNW=<w> = the near term's weight. Sets the scope itself; give it its own OUT.
  if [ -n "${GN:-}" ]; then
    GK=18; [ "$GN" = joint ] && GK=$(( ${GNJG:-9} + ${GNJN:-9} ))   # total neighbours per centre = global + near
    NB=(--num_neighbors_in_segment $GK --num_neighbors_out_segment 0 --switch_nin $GK --switch_nout 0 \
        --neighbor_sampling distance_bands --band_k 18 --near_only --band_quantiles ${NEAR:?GN needs NEAR} --gn_near_weight ${GNW:-1} ${NEARDIAM:+--band_diam_frac})   # NEARDIAM=1 (2026-12-14): ring edge = NEAR x lift diameter
    MUSCOPE=global_near_aniso
    # GNSW = first near step (default 150), GNITER = total steps (default 298): e.g. GNSW=101 GNITER=200 = 100 global + 100 near
    # GNSHRINK=<q> (2026-12-07): the near ring shrinks from 100% to quantile q over the near steps. GNSEQG=<k> (2026-12-07): k global neighbours kept in the near stage of seq; GNNEARL2=<w>: the L2 weight of the near stage. GNMUFIX=1 (2026-12-08): near ellipses frozen at the global one; GNMU=learned|frozen|circle|shared, GNMUMULT=<k>, GNMUPULL=<w>
    case $GN in seq) NB+=(--gn_global_k 18 --gn_near_k 0 --gn_switch_step ${GNSW:-150} ${GNSEQG:+--gn_seq_global_k $GNSEQG} ${GNNEARL2:+--gn_near_l2 $GNNEARL2} ${GNSHRINK:+--gn_shrink_to $GNSHRINK} ${GNMUFIX:+--gn_near_mu_frozen} ${GNMU:+--gn_near_mu $GNMU} ${GNMUMULT:+--gn_near_mu_mult $GNMUMULT} ${GNMUPULL:+--gn_near_mu_pull $GNMUPULL} ${GNCONF:+--gn_near_mu_conf $GNCONF} ${GNONE:+--gn_near_one_center $GNONE}); NITER=${GNITER:-298};;   # GNONE=<i> (2026-12-13): near stage with centre i only
      global) GK=${GNK:-18}; NB=(--num_neighbors_in_segment $GK --num_neighbors_out_segment 0 --switch_nin $GK --switch_nout 0 \
        --neighbor_sampling distance_bands --band_k 18 --near_only --band_quantiles $NEAR --gn_near_weight ${GNW:-1} --gn_global_k $GK --gn_near_k 0);;   # GNK=<k> (2026-12-10): k uniform neighbours   # global only, 18 uniform neighbours = stage 1 of seq (NEAR only builds the unused ring)
      *) NB+=(--gn_global_k ${GNJG:-9} --gn_near_k ${GNJN:-9} ${GNMU:+--gn_near_mu $GNMU} ${GNMUMULT:+--gn_near_mu_mult $GNMUMULT} ${GNMUPULL:+--gn_near_mu_pull $GNMUPULL});; esac   # joint: GNJG/GNJN = global / near neighbours per step (Tal 2026-12-09: 18 + 18 = main + near); GNMU=shared = near uses the global ellipse; GNMU=circle GNMUMULT=k = near is a circle of the live global radius / k (2026-12-10); GNMUPULL=<w> (2026-12-16) = near ellipses pulled to the live global
  fi
  EV=(--arm zs=$P1/pred_f.pth)
  [ $ZSBP = 0 ] || [ -f $B/lvis${i}_zs_backproj.png ] || backproj zs $P1/pred_f.pth   # the zero-shot picture, next to the arms'
  for a in 2d_stage1=$d/encoder_loraW_all_r4_phase2/alpha_stageA_end/alpha0.5/pred_f.pth \
           lifted_stage1=$L/encoder_loraW_all_r4_phase2_lifted_full/alpha_stageA_end/alpha0.5/pred_f.pth; do
    if [ -f ${a#*=} ]; then EV+=(--arm $a); fi; done
  declare -A RUN_OF=()                                                  # lift file -> the arm that trained on it
  for a in $ARMS; do
    ARM=${a%%=*}; SPEC=${a#*=}; PM=$PIXMAP; [[ $SPEC == *@* ]] && PM=${SPEC#*@}; LIFT=$G/${CLASS}_${tag}_${SPEC%@*}_lift.pth; P2=$O/$ARM
    [ -e $LIFT ] || { echo "lvis$i $ARM: no lift $LIFT, skipped"; continue; }
    real=$(realpath $LIFT)@$PM
    if [ -n "${RUN_OF[$real]:-}" ]; then                                # same lift as an earlier arm: reuse its run
      arms $ARM $O/${RUN_OF[$real]}
      [ -f $B/lvis${i}_${ARM}_backproj.png ] || cp $B/lvis${i}_${RUN_OF[$real]}_backproj.png $B/lvis${i}_${ARM}_backproj.png
      echo "lvis$i $ARM: same lift as ${RUN_OF[$real]}, reused"; continue
    fi
    RUN_OF[$real]=$ARM
    TL=$O/${tag}_mask_geo_table_${ARM}_seed0.pth
    [ $CACHE = 1 ] && TL=$C/${tag}_lifted_$(stat -L -c '%n %s %Y' $LIFT | cat - <(echo $PM ${CENTERS:-table} ${FPSN:-} ${SEED:-}) | md5sum | cut -c1-10)_seed0.pth
    if [ ! -f $P2/alpha/alpha$A0/pred_f.pth ]; then
      FLIP=(); if [ $FLIPW != 0 ]; then                                  # flip consistency: features of the left-right flipped crop
        FF=$d/${tag}_pix_sdsquare_fuse16_flip.pth
        [ -f $FF ] || { python -c "from PIL import Image, ImageOps; ImageOps.mirror(Image.open('$d/$tag.png')).save('$d/${tag}_flip.png')"
          t python analysis/extract_dino_sd_features.py --img_path $d/${tag}_flip.png --save_dir $d --output_path $FF --sd_frame square_pad --cpu_postprocess > $O/features_flip.log 2>&1; }
        FLIP=(--flip_weight $FLIPW --flip_features_path $FF); fi
      CF=(); CT=(); [ "${CENTERS:-}" = fps ] && { CF=(--centers fps --fine_seg_path $d/${tag}_fine_segments.pth ${FPSN:+--fps_n $FPSN}); CT=(--centers_from_table ${FPSN:+--num_center_pixels $FPSN}); }; [ "${CENTERS:-}" = random ] && { CF=(--centers random ${FPSN:+--fps_n $FPSN}); CT=(--centers_from_table --single_segment ${FPSN:+--num_center_pixels $FPSN}); }   # CENTERS=random (Tal, 2026-12-20): centres uniform over visible ray-hit pixels, whole mask = one segment   # FPSN=<n> (2026-12-10): n fps centres   # CENTERS=fps (Tal, 2026-11-30): centres evenly spread on the lift
      [ -f ${TL%.pth}_meta.json ] && [ -f $TL ] || t python analysis/build_lifted_geodesic_table.py --lift_path $LIFT --table_2d $T2 --out_path $TL --pix_map $PM ${CF[@]+"${CF[@]}"} > $O/tablelifted_$ARM.log 2>&1
      DROP=(); [ $DROPMISS = 0 ] || DROP=(--drop_pixels_mask_path ${TL%.pth}_miss.pth)   # the lift's pixels with no surface point: never trained on
      DL=$(python -c "import json; print(json.load(open('${TL%.pth}_meta.json'))['true_diameter_2d'])")
      [ -f $P2/encoder_checkpoint.pth ] || t env PYTHONUNBUFFERED=1 python phase2/train_relational_loss_l2norm.py --obj_path $OBJ --name $NAME --init_encoder_dir $P1 \
          --object_mask_path $d/${tag}_mask.pth --fine_seg_path $d/${tag}_fine_segments.pth --pix_dino_features_path $F \
          --width 2304 --n_classes 2304 --geodesic --temperature ${TEMP:-0.01} --train_seed 0 --seed ${SEED:-0} --geo_diag_2d $DL \
          --geo_table_3d_path $GEO3D --geo_table_2d_path $TL \
          ${RELW:+--relational_weight $RELW} --mu_mode learned --mu_scope ${MUSCOPE:-global_then_segment_aniso} --mu_lr 5e-2 ${MUSMOOTH:+--mu_smooth_weight $MUSMOOTH} --mu_fit_space abs "${NB[@]}" --mu_switch_step 150 --num_iters ${NITER:-149} \
          ${SELFDISP:+--self_disp_weight $SELFDISP} ${DROPC:+--drop_centers $DROPC} ${GNMULR:+--gn_near_mu_lr_mult $GNMULR} ${HINGE:+--near_hinge_weight $HINGE} ${HINGETAU:+--near_hinge_tau $HINGETAU} --cyc_weight 1.676e-05 --cyc_v2 --cyc_temperature 0.05 --cyc_return_all_pixels --cyc_return_stride 3 \
          --lora_w_rank $LORA_RANK --lora_w_train_alpha $LORA_TALPHA --lora_w_l2 $LORA_L2 --lora_w_layers all --lora_w_lr 1e-3 ${AMODAL[@]+"${AMODAL[@]}"} $([ -n "${KEEPSTEPS:-}" ] && echo --checkpoint_every $KEEPSTEPS || echo --no_step_checkpoints) ${FLIP[@]+"${FLIP[@]}"} ${DROP[@]+"${DROP[@]}"} ${CT[@]+"${CT[@]}"} --out_dir $P2 > $P2.train.log 2>&1
      python analysis/export_pred_f_lora_alpha.py --obj_path $OBJ --name $NAME --phase1_checkpoint $P1/encoder_checkpoint.pth \
          --lora_checkpoint $P2/encoder_checkpoint.pth --alphas $ALPHAS --out_dir $P2/alpha > /dev/null
      # KEEPSTEPS=<k> (Tal, 2026-12-11, 107510 compression study): a step checkpoint every k steps -> $P2/steps/step<n>/alpha1/pred_f.pth
      if [ -n "${KEEPSTEPS:-}" ]; then for ck in $P2/encoder_checkpoint_step*.pth; do sn=$(basename $ck .pth); sn=${sn#encoder_checkpoint_}
        python analysis/export_pred_f_lora_alpha.py --obj_path $OBJ --name $NAME --phase1_checkpoint $P1/encoder_checkpoint.pth \
          --lora_checkpoint $ck --alphas 1 --out_dir $P2/steps/$sn > /dev/null; done; fi
      rm -f $P2/encoder_checkpoint*.pth; [ $CACHE = 1 ] || rm -f $TL ${TL%.pth}_miss.pth
    fi
    arms $ARM $P2
    [ -f $B/lvis${i}_${ARM}_backproj.png ] || backproj $ARM $P2/alpha/alpha$BPALPHA/pred_f.pth   # BPALPHA must be in ALPHAS
  done
  unset RUN_OF
  python analysis/eval_lvis_ours.py --run_dir $d --tag $tag --obj_path $OBJ --name $NAME --geodesics_path $GEO228 --out_json $O/eval_all.json \
      --pixel_features_path $F "${EV[@]}" > $O/eval_all.log 2>&1
  python -c "
import json; r = json.load(open('$O/eval_all.json'))['arms']
print('STAGE1 RAY $i: ' + ' | '.join('%s %.1f' % (a, v['soft_snap']['all']['mean']) for a, v in r.items()))"
  if [ -f $O/meta_2d_fullrun.json ]; then cp $O/meta_2d_fullrun.json $d/${tag}_mask_geo_table_2d_seed0_meta.json; fi
  [ $KEEP = 1 ] || [ $CACHE = 1 ] || rm -f $T2 $F
  if [ $LEAN = 1 ]; then rm -f $O/*/pred_f.pth $O/*/alpha/alpha*/pred_f.pth; fi
  rmdir $O/.lock; trap - EXIT
done
echo "ALL STAGE1 RAY DONE"
