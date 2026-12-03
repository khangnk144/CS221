#!/bin/bash
# A15 on public checkpoints (eval only), Tesla P40 GPU 4
umask 000
export HF_HOME=/AIClub_NAS/core_baotg/khang/cache TRANSFORMERS_CACHE=/AIClub_NAS/core_baotg/khang/cache/transformers XDG_CACHE_HOME=/AIClub_NAS/core_baotg/khang/cache TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4
E=/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis
cd /AIClub_NAS/core_baotg/khang/CS221/code/scripts
/AIClub_NAS/core_baotg/khang/envs/cs221-diffcse/bin/python run_analysis.py --config /AIClub_NAS/core_baotg/khang/CS221/code/configs/A15_public.json --out-dir $E
echo "EXIT $?"
