#!/usr/bin/env bash
# D06 launcher (screen cs221_D06). Eval only, fp32, Tesla P40.
set -uo pipefail
umask 000
export HF_HOME=/AIClub_NAS/core_baotg/khang/cache
export HF_HUB_CACHE=/AIClub_NAS/core_baotg/khang/cache/hub
export TRANSFORMERS_CACHE=/AIClub_NAS/core_baotg/khang/cache/transformers
export TORCH_HOME=/AIClub_NAS/core_baotg/khang/cache/torch
export XDG_CACHE_HOME=/AIClub_NAS/core_baotg/khang/cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=4
E=/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-D06-public-promptbert-sts-test
cd /AIClub_NAS/core_baotg/khang/CS221/code/scripts
/AIClub_NAS/core_baotg/khang/envs/cs221-diffcse/bin/python eval_promptbert.py \
  --config /AIClub_NAS/core_baotg/khang/CS221/code/configs/D06.json --exp-dir "$E"
echo "exit=$?"
chmod -R a+rwX "$E"
