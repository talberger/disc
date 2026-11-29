#!/bin/bash
# SynergyAmodal parameter sweep on a few instances (Tal, 2026-11-29: bear 42070 not completed, 90357 keeps the plants inside the visible
# mask): caption x cfg_text x erode (1 | 5 = app.py range 1-5) x seed, images only (no lift). Out: <dir>/<tag>_amodal_samples_sw_<cfg>.npz + figure.
O=/workspace/newm/amalt; X=/workspace/disc/external/amodal_alt; export HF_HOME=/root/amalt/hf
grep -E "lvis(${SW_IDS:-7107|42070|90357|7108|215349|79981})\b" $O/jobs.tsv > $O/jobs_sweep.tsv
cd /root/amalt/SynergyAmodal
for cap in "a {c}" "a complete {c}, whole body"; do ci=$([ "$cap" = "a {c}" ] && echo c0 || echo c1)
for ct in 1 3; do for er in 1 5; do for sd in 0 1; do
  /root/amalt/synenv/bin/python $X/run_syn.py --jobs $O/jobs_sweep.tsv --caption "$cap" --cfg_text $ct --erode $er --seed $sd --suffix sw_${ci}_t${ct}_e${er}_s$sd 2>&1 | grep -E "lvis|DONE|Error"
done; done; done; done
echo SWEEP DONE
