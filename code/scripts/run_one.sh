#!/usr/bin/env bash
# Run ONE prepared training run end to end (called by our GPU scheduler gpu_queue.py, not included here, locally or on a remote host via ssh+screen).
# Usage: run_one.sh <exp_dir>     (gpu_queue.py runs the pinned copy <exp_dir>/run_one.sh)
# <exp_dir> must already contain (written by gpu_queue.py):
#   code/        git worktree of the pinned commit (we run from code/diffcse; repo uses ./SentEval and ./data)
#   args.txt     train.py arguments, one per line (without --output_dir/--logging_dir)
#   run.env      KEY=VALUE lines: RUN_ID, KEEP_CKPT (0/1), EXPECTED_STEPS, CUDA_VISIBLE_DEVICES, GPU_LABEL,
#                PY (env python), VRAM_POLL_SEC
# Writes: train.log, train.pid, gpu_mem.log, vram_peak.txt, out/ (train.py output), criteria.txt,
#   eval_sts_test.log (KEEP_CKPT=1), status.json. All timestamps UTC. train.log, gpu_mem.log and run_one.out are
#   appended (a resume relaunch in place continues them; the previous attempt's vram_peak.txt goes to
#   vram_peak_history.txt); after status done resume/ (train.py --resume_dir) keeps only DONE.
# Never deletes anything outside <exp_dir>. KEEP_CKPT=0 runs that passed drop their raw weights; KEEP_CKPT=1 runs
# keep pytorch_model.bin and drop optimizer.pt/scheduler.pt after the STS test.
set -uo pipefail
umask 000
EXP=$1
cd "$EXP" || { echo "[run_one] ERROR: no exp dir $EXP" >&2; exit 2; }
set -a; source "$EXP/run.env"; set +a
export HF_HOME=/AIClub_NAS/core_baotg/khang/cache
export HF_HUB_CACHE=/AIClub_NAS/core_baotg/khang/cache/hub
export TRANSFORMERS_CACHE=/AIClub_NAS/core_baotg/khang/cache/transformers
export TORCH_HOME=/AIClub_NAS/core_baotg/khang/cache/torch
export XDG_CACHE_HOME=/AIClub_NAS/core_baotg/khang/cache
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

status() {  # state, note
  "$PY" - "$EXP" "$1" "$2" <<'PY'
import datetime, json, os, sys
exp, state, note = sys.argv[1:4]
env = dict(l.strip().split("=", 1) for l in open(os.path.join(exp, "run.env")) if "=" in l)
s = {"run_id": env.get("RUN_ID"), "state": state, "note": note,
     "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
     "host": os.uname().nodename, "gpu": env.get("GPU_LABEL"), "expected_steps": int(env.get("EXPECTED_STEPS", 0))}
def optional(what, fn):  # an unreadable optional file must never prevent status.json from being written
    try:
        fn()
    except Exception as e:
        s.setdefault("status_build_errors", []).append(f"{what}: {e!r}")
        print(f"[run_one] ERROR: status.json: could not read {what}: {e!r}; field left out", file=sys.stderr)
def read_state():
    ts = os.path.join(exp, "out", "trainer_state.json")
    if os.path.exists(ts):
        t = json.load(open(ts))
        s.update(global_step=t.get("global_step"), best_metric=t.get("best_metric"),
                 best_model_checkpoint=t.get("best_model_checkpoint"))
def read_results():
    for name in ("train_results.txt", "eval_results.txt"):
        p = os.path.join(exp, "out", name)
        if os.path.exists(p):
            s[name] = dict(l.strip().split(" = ", 1) for l in open(p) if " = " in l)
    if "train_steps_per_second_this_process" in s.get("train_results.txt", {}):  # written with --resume_dir
        tr = s["train_results.txt"]
        s["steps_per_sec_incl_eval"] = float(tr["train_steps_per_second_this_process"])
        s["steps_per_sec_note"] = (f"steps run by the last train.py process ({tr.get('train_steps_this_process')}, "
                                   f"resumed from step {tr.get('resumed_from_step')}) / its train_runtime, incl. eval")
    elif "train_samples_per_second" in s.get("train_results.txt", {}):
        s["steps_per_sec_incl_eval"] = float(s["train_results.txt"]["train_samples_per_second"])
        s["steps_per_sec_note"] = "transformers 4.2.1 reports steps/sec incl. eval under the name train_samples_per_second"
def read_vram():  # max over this attempt (vram_peak.txt) and earlier attempts (vram_peak_history.txt)
    peaks = {"own_pid_peak_mib": 0, "card_peak_mib": 0}
    files = [p for p in (os.path.join(exp, "vram_peak_history.txt"), os.path.join(exp, "vram_peak.txt")) if os.path.exists(p)]
    for p in files:
        for l in open(p):
            k, _, v = l.strip().partition("=")
            if k in peaks:
                peaks[k] = max(peaks[k], int(v))
    if files:
        own, card = peaks["own_pid_peak_mib"], peaks["card_peak_mib"]
        s["peak_vram_mib"] = own if own > 0 else card
        s["peak_vram_files"] = [os.path.basename(p) for p in files]
        s["peak_vram_kind"] = ("own train.py PID (nvidia-smi --query-compute-apps)" if own > 0 else
                               "card-level incl. other users: train.py PID not listed by nvidia-smi (e.g. container PID namespace)")
optional("out/trainer_state.json", read_state)
optional("train/eval_results.txt", read_results)
optional("vram_peak.txt", read_vram)
sts = os.path.join(exp, "eval_sts_test.log")
if os.path.exists(sts):
    try:  # last line of evaluation.py: "<model path> {json of the STS test table}"
        last = [l for l in open(sts, errors="replace") if "{" in l][-1]
        s["sts_test"] = json.loads(last[last.index("{"):])
        s["sts_test_avg"] = s["sts_test"].get("Avg.")
    except Exception as e:
        s["sts_test_parse_error"] = repr(e)
        print(f"[run_one] ERROR: cannot parse the STS test JSON line of {sts}: {e!r}; status.json has no sts_test_avg", file=sys.stderr)
tmp = os.path.join(exp, "status.json.tmp")
json.dump(s, open(tmp, "w"), indent=1)
os.replace(tmp, os.path.join(exp, "status.json"))
print("[run_one] status:", json.dumps(s))
PY
}

TPID=
on_signal() {  # signal name
  trap - TERM HUP INT
  echo "[run_one] $RUN_ID got SIG$1 at $(date -u -Is); sending TERM to train.py (pid ${TPID:-not started}), writing status failed"
  [[ -n "$TPID" ]] && kill -TERM "$TPID" 2>/dev/null
  status failed "killed by signal $1"
  exit 1
}
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
trap 'on_signal INT' INT

echo "[run_one] $RUN_ID start $(date -u -Is) host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ($GPU_LABEL)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv > gpu_start.txt 2>&1
# Every VRAM_POLL_SEC: card-level memory (incl. other users) and train.py's own memory, matched by PID. Inside a
# container nvidia-smi may list host PIDs only, then own stays NA and the peak falls back to card-level.
monitor() {
  local own_peak=0 card_peak=0 card own pid
  while true; do
    pid=$(cat "$EXP/train.pid" 2>/dev/null)
    card=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null | tr -d ' ')
    own=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null \
          | awk -F', *' -v p="$pid" '$1 == p {print $2}')
    echo "$(date -u -Is) card_used_mib=${card:-NA} train_pid=${pid:-NA} own_used_mib=${own:-NA}"
    [[ "$card" =~ ^[0-9]+$ ]] && (( card > card_peak )) && card_peak=$card
    [[ "$own" =~ ^[0-9]+$ ]] && (( own > own_peak )) && own_peak=$own
    printf 'own_pid_peak_mib=%s\ncard_peak_mib=%s\n' "$own_peak" "$card_peak" > "$EXP/vram_peak.txt"
    sleep "$VRAM_POLL_SEC"
  done
}
# A relaunch in place: keep the previous attempt's peaks (status.json reports the max over all attempts).
if [[ -s vram_peak.txt ]]; then
  { echo "# earlier attempt, archived $(date -u -Is)"; cat vram_peak.txt; } >> vram_peak_history.txt && rm -f vram_peak.txt \
    || echo "[run_one] ERROR: could not archive vram_peak.txt into vram_peak_history.txt; this attempt overwrites it"
fi
monitor >> gpu_mem.log 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

mapfile -t ARGS < args.txt
cd "$EXP/code/diffcse"
START=$(date +%s)
# Append: a relaunch (gpu_queue.py resume in place) continues the same train.log after a separator.
echo "===== [run_one] $RUN_ID train.py launch $(date -u -Is) host=$(hostname) =====" >> "$EXP/train.log"
"$PY" train.py "${ARGS[@]}" --output_dir "$EXP/out" --logging_dir "$EXP/tb" >> "$EXP/train.log" 2>&1 &
TPID=$!
echo "$TPID" > "$EXP/train.pid"
wait "$TPID"
RC=$?
kill "$MON" 2>/dev/null   # peaks cover train.py only
echo "train_rc=$RC seconds=$(( $(date +%s) - START ))" > "$EXP/train_rc.txt"
rm -rf "$EXP/code/diffcse/data/text" "$EXP/code/diffcse/data/csv" "$EXP"/code/diffcse/data/._* 2>/dev/null   # per-run datasets cache
# datasets 1.2.1 writes its loader-script cache with mode 600; keep it usable by the other uid (two different uids)
chmod -R a+rwX "$HF_HOME/datasets" "$HF_HOME/modules" 2>/dev/null || echo "[run_one] WARN: could not chmod datasets/modules cache (files of another uid)"
cd "$EXP"

if [[ $RC -ne 0 ]]; then status failed "train.py exit $RC (see train.log)"; exit 1; fi
# Completion checks: full steps, no NaN loss, dev metrics present. criteria.txt always gets a reason.
"$PY" - "$EXP" "$EXPECTED_STEPS" <<'PY'
import json, math, os, sys
exp, expected = sys.argv[1], int(sys.argv[2])
bad = []
try:
    t = json.load(open(os.path.join(exp, "out", "trainer_state.json")))
    if t.get("global_step") != expected: bad.append(f"global_step {t.get('global_step')} != {expected}")
    if any(("loss" in h and not math.isfinite(h["loss"])) for h in t.get("log_history", [])): bad.append("non-finite loss")
    ev = open(os.path.join(exp, "out", "eval_results.txt")).read()
    for k in ("eval_stsb_spearman", "eval_avg_transfer"):
        if k not in ev: bad.append(f"{k} missing in eval_results.txt")
except Exception as e:
    bad.append(f"criteria check crashed: {e!r}")
open(os.path.join(exp, "criteria.txt"), "w").write("PASS\n" if not bad else "FAIL\n" + "\n".join(bad) + "\n")
sys.exit(1 if bad else 0)
PY
CRC=$?
[[ $CRC -ne 0 && ! -s criteria.txt ]] && printf 'FAIL\ncriteria script exited %s without writing a reason\n' "$CRC" > criteria.txt
if [[ $CRC -ne 0 ]]; then status failed "completion checks failed: $(tail -n +2 criteria.txt | tr '\n' ';')"; exit 1; fi

if [[ "$KEEP_CKPT" == "1" ]]; then
  # STS test, once, on the selected (best STS-B dev) checkpoint; the weights stay, optimizer/scheduler state goes
  (cd "$EXP/code/diffcse" && "$PY" evaluation.py --model_name_or_path "$EXP/out" --pooler cls_before_pooler \
      --task_set sts --mode test) > "$EXP/eval_sts_test.log" 2>&1 \
    || { status failed "STS test eval failed (see eval_sts_test.log)"; exit 1; }
  find "$EXP/out" -maxdepth 2 \( -name 'optimizer.pt' -o -name 'scheduler.pt' \) -delete
else
  # ablation run: only dev numbers are needed (eval_results.txt) -> drop raw weights
  find "$EXP/out" -maxdepth 2 \( -name 'pytorch_model.bin' -o -name 'optimizer.pt' -o -name 'scheduler.pt' \) -delete
fi
trap - TERM HUP INT
status done "ok"
# A passed run needs no resume state (train.py already dropped the states and wrote resume/DONE). DONE stays:
# it makes train.py refuse to train into this run again and gpu_queue.py never relaunch it.
if [[ -e "$EXP/resume" ]]; then
  echo "[run_one] cleaning $EXP/resume after status done (keeping DONE); it held: $(ls -A "$EXP/resume" | tr '\n' ' ')"
  rm -rf "$EXP"/resume/LOCK "$EXP"/resume/LOCK.tmp-* "$EXP"/resume/state-* "$EXP"/resume/tmp-state-* \
    || echo "[run_one] ERROR: could not clean $EXP/resume; remove its LOCK/state-* by hand"
fi
echo "[run_one] $RUN_ID done $(date -u -Is)"
