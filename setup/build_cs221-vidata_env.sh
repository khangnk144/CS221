#!/usr/bin/env bash
# Build /AIClub_NAS/core_baotg/khang/envs/cs221-vidata (D12: Vietnamese Wikipedia -> 1M training sentences)
# Python 3.9 + wikiextractor 3.0.6 (pure Python, no other deps). make_vi_data.py itself needs only the stdlib.
# Re-runnable: an existing env is left untouched unless REBUILD=1. Freeze: requirements-cs221-vidata.freeze.txt
set -euo pipefail
umask 000

ENV=/AIClub_NAS/core_baotg/khang/envs/cs221-vidata
SETUP=/AIClub_NAS/core_baotg/khang/CS221/setup
UV=/workingspace_aiclub/WorkingSpace/Personal/core_baotg/khang/envs/uvbin/uv
PYVER=3.9.25

export UV_CACHE_DIR=/AIClub_NAS/core_baotg/khang/cache/uv
export UV_PYTHON_INSTALL_DIR=/AIClub_NAS/core_baotg/khang/envs/uv-python
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300

if [[ -x "$ENV/bin/python" && "${REBUILD:-0}" != "1" ]]; then
  echo "[build] $ENV already exists; set REBUILD=1 to rebuild. Nothing done."
  exit 0
fi
"$UV" venv --python "$PYVER" --seed "$ENV"
"$UV" pip install --python "$ENV/bin/python" "wikiextractor==3.0.6"
"$UV" pip freeze --python "$ENV/bin/python" > "$SETUP/requirements-cs221-vidata.freeze.txt"
chmod -R a+rwX "$ENV" "$SETUP/requirements-cs221-vidata.freeze.txt"
echo "[build] done: $ENV"
