#!/bin/bash
# AIRCC GPU-hour usage for the "LLM simulator" project (cycle5_tau_lang_prj).
# Usage: bash scripts/aircc_usage.sh [START_DATE]   (default: 7 days ago)
# Needs the TAU VPN. Prints: project budget line (sdata), my GPU-hours and the
# whole project's GPU-hours since START_DATE, split by user and partition.
ACC=cycle5_tau_lang_prj
START=${1:-$(date -v-7d +%Y-%m-%d 2>/dev/null || date -d '7 days ago' +%Y-%m-%d)}
ssh -o ConnectTimeout=15 -o BatchMode=yes talberger3@slurm-login.iucc.ac.il "
echo @@
sdata | awk 'NR==1 || /GPU-Purchased/ || /^$ACC /'
echo
echo \"since $START (sacct, GPU-hours = GPUs x elapsed):\"
sacct -A $ACC -a -S $START -X -n -P -o User,Partition,ElapsedRaw,AllocTRES |
awk -F'|' -v me=talberger3 '{
  g=0; if (match(\$4, /gres\\/gpu=[0-9]+/)) g=substr(\$4, RSTART+9, RLENGTH-9)
  h=g*\$3/3600; tot+=h; byu[\$1]+=h; byp[\$2]+=h; if (\$1==me) mine+=h; n++ }
END {
  printf \"  me: %.2f h | project: %.2f h | jobs: %d\n\", mine, tot, n
  for (u in byu) printf \"  user %-16s %.2f h\n\", u, byu[u]
  for (p in byp) printf \"  partition %-11s %.2f h\n\", p, byp[p] }'
" 2>&1 | sed -n '/@@/,$p' | tail -n +2
