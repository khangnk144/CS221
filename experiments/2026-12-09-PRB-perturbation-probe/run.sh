#!/bin/bash
# PRB perturbation probe (eval-only fp32). Usage: bash run.sh <P40 index 0|1|3|4>   (check nvidia-smi first)
# Launch in screen:  screen -dmS cs221_probe bash /AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-09-PRB-perturbation-probe/run.sh <gpu>
set -o pipefail
GPU=${1:?give a P40 index (0, 1, 3 or 4)}
case "$GPU" in 0|1|3|4) ;; *) echo "only P40 cards 0,1,3,4 for eval-only jobs"; exit 1;; esac
export HF_HOME=/AIClub_NAS/core_baotg/khang/cache HF_HUB_CACHE=/AIClub_NAS/core_baotg/khang/cache/hub \
  TRANSFORMERS_CACHE=/AIClub_NAS/core_baotg/khang/cache/transformers TORCH_HOME=/AIClub_NAS/core_baotg/khang/cache/torch \
  XDG_CACHE_HOME=/AIClub_NAS/core_baotg/khang/cache TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
umask 000
# never launch a duplicate (RULE 4): another probe process, or more than one cs221_probe screen -> stop
if pgrep -f "python.* probe_perturbation.py" > /dev/null; then
  echo "probe_perturbation.py is already running:"; pgrep -fa "python.* probe_perturbation.py"; exit 1
fi
if [ "$(screen -ls | grep -c '[.]cs221_probe[[:space:]]')" -gt 1 ]; then
  echo "more than one screen named cs221_probe:"; screen -ls | grep cs221_probe; exit 1
fi
EXP=/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-09-PRB-perturbation-probe
cd /AIClub_NAS/core_baotg/khang/CS221/code/scripts || exit 1
echo "$(date -u +%FT%TZ) host $(hostname) gpu $GPU commit $(git -C /AIClub_NAS/core_baotg/khang/CS221/code rev-parse HEAD)" | tee -a $EXP/run.log
/AIClub_NAS/core_baotg/khang/envs/cs221-diffcse/bin/python probe_perturbation.py \
  --config /AIClub_NAS/core_baotg/khang/CS221/code/configs/probe_perturbation.json --exp-dir $EXP 2>&1 | tee -a $EXP/run.log
echo "EXIT $?" | tee -a $EXP/run.log
