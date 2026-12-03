#!/usr/bin/env bash
# D12-vists-existing launcher. Usage: run.sh [extra args for eval_vists.py, e.g. --datasets stsb_test]
# Eval only, fp32, Tesla P40. Resumable: results with the same key are skipped.
set -uo pipefail
umask 000
export HF_HOME=/AIClub_NAS/core_baotg/khang/cache
export HF_HUB_CACHE=/AIClub_NAS/core_baotg/khang/cache/hub
export TRANSFORMERS_CACHE=/AIClub_NAS/core_baotg/khang/cache/transformers
export TORCH_HOME=/AIClub_NAS/core_baotg/khang/cache/torch
export XDG_CACHE_HOME=/AIClub_NAS/core_baotg/khang/cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4}
E=/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-03-D12-vists-existing
CONFIG=/AIClub_NAS/core_baotg/khang/CS221/code/configs/D12_vists_existing.json
PY=/AIClub_NAS/core_baotg/khang/envs/cs221-diffcse/bin/python
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
cp "$CONFIG" "$E/config_D12_vists_existing.json.$STAMP"
cp /AIClub_NAS/core_baotg/khang/CS221/code/configs/D12_vists_data.json "$E/config_D12_vists_data.json.$STAMP"
{
  echo "### $(date -u -Is) host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"
  echo "code commit: $(git -C /AIClub_NAS/core_baotg/khang/CS221/code rev-parse HEAD) dirty=$(git -C /AIClub_NAS/core_baotg/khang/CS221/code status --porcelain --untracked-files=no | wc -l)"
  echo "env: $PY ($($PY -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'))"
  echo "cmd: cd /AIClub_NAS/core_baotg/khang/CS221/code/scripts && $PY eval_vists.py --config $CONFIG --exp-dir $E $*"
} >> "$E/cmd.txt"
cd /AIClub_NAS/core_baotg/khang/CS221/code/scripts
"$PY" eval_vists.py --config "$CONFIG" --exp-dir "$E" "$@" 2>&1 | tee -a "$E/run.log"
RC=${PIPESTATUS[0]}
echo "### exit $RC $(date -u -Is)" | tee -a "$E/run.log"
exit $RC
