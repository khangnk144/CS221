import collections
import hashlib
import inspect
import math
import random
import socket
import sys
import os
import re
import json
import shutil
import time
import warnings
from pathlib import Path
import importlib.util
from packaging import version
from transformers import Trainer
from transformers.modeling_utils import PreTrainedModel
from transformers.training_args import ParallelMode, TrainingArguments
from transformers.utils import logging
from transformers.trainer_utils import (
    PREFIX_CHECKPOINT_DIR,
    BestRun,
    EvalPrediction,
    HPSearchBackend,
    PredictionOutput,
    TrainOutput,
    default_compute_objective,
    default_hp_space,
    set_seed,
    speed_metrics,
)
from transformers.file_utils import (
    WEIGHTS_NAME,
    is_apex_available,
    is_datasets_available,
    is_in_notebook,
    is_torch_tpu_available,
)
from transformers.trainer_callback import (
    CallbackHandler,
    DefaultFlowCallback,
    PrinterCallback,
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from transformers.trainer_pt_utils import (
    reissue_pt_warnings,
)

from transformers.utils import logging
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
import torch
import torch.nn as nn
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import RandomSampler, SequentialSampler

if is_torch_tpu_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    import torch_xla.distributed.parallel_loader as pl

if is_apex_available():
    from apex import amp

if version.parse(torch.__version__) >= version.parse("1.6"):
    _is_native_amp_available = True
    from torch.cuda.amp import autocast

if is_datasets_available():
    import datasets

from transformers.trainer import _model_unwrap
from transformers.optimization import Adafactor, AdamW, get_scheduler
import copy
# Set path to SentEval
PATH_TO_SENTEVAL = './SentEval'
PATH_TO_DATA = './SentEval/data'

# Import SentEval
sys.path.insert(0, PATH_TO_SENTEVAL)
import senteval
import numpy as np
from datetime import datetime
from filelock import FileLock

logger = logging.get_logger(__name__)


class ResumeLockLost(RuntimeError):
    """The --resume_dir lock belongs to another process: this one must stop writing (always fatal)."""


class CLTrainer(Trainer):

    def evaluate(
        self,
        eval_dataset: Optional[Dataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
        eval_senteval_transfer: bool = False,
    ) -> Dict[str, float]:

        # SentEval prepare and batcher
        def prepare(params, samples):
            return

        def batcher(params, batch):
            sentences = [' '.join(s) for s in batch]
            batch = self.tokenizer.batch_encode_plus(
                sentences,
                return_tensors='pt',
                padding=True,
            )
            for k in batch:
                batch[k] = batch[k].to(self.args.device)
            with torch.no_grad():
                outputs = self.model(**batch, output_hidden_states=True, return_dict=True, sent_emb=True)
                pooler_output = outputs.pooler_output
            return pooler_output.cpu()

        # Set params for SentEval (fastmode)
        task_path = PATH_TO_DATA
        if self.args.senteval_data_dir is not None:
            task_path = self.args.senteval_data_dir
            if not os.path.isdir(os.path.join(task_path, 'downstream')):
                raise FileNotFoundError(f"--senteval_data_dir {task_path} has no downstream/ folder")
            logger.info(f"SentEval data from --senteval_data_dir {task_path} (not {PATH_TO_DATA})")
        params = {'task_path': task_path, 'usepytorch': True, 'kfold': 5}
        params['classifier'] = {'nhid': 0, 'optim': 'rmsprop', 'batch_size': 128,
                                            'tenacity': 3, 'epoch_size': 2}

        se = senteval.engine.SE(params, batcher, prepare)
        tasks = ['STSBenchmark', 'SICKRelatedness']
        if eval_senteval_transfer or self.args.eval_transfer:
            tasks = ['STSBenchmark', 'SICKRelatedness', 'MR', 'CR', 'SUBJ', 'MPQA', 'SST2', 'TREC', 'MRPC']
        self.model.eval()
        results = se.eval(tasks)
        
        stsb_spearman = results['STSBenchmark']['dev']['spearman'][0]
        sickr_spearman = results['SICKRelatedness']['dev']['spearman'][0]

        metrics = {"eval_stsb_spearman": stsb_spearman, "eval_sickr_spearman": sickr_spearman, "eval_avg_sts": (stsb_spearman + sickr_spearman) / 2} 
        if eval_senteval_transfer or self.args.eval_transfer:
            avg_transfer = 0
            for task in ['MR', 'CR', 'SUBJ', 'MPQA', 'SST2', 'TREC', 'MRPC']:
                avg_transfer += results[task]['devacc']
                metrics['eval_{}'.format(task)] = results[task]['devacc']
            avg_transfer /= 7
            metrics['eval_avg_transfer'] = avg_transfer

        self.log(metrics)
        return metrics
        
    def _save_checkpoint(self, model, trial, metrics=None):
        """
        Compared to original implementation, we change the saving policy to
        only save the best-validation checkpoints.
        """

        # In all cases, including ddp/dp/deepspeed, self.model is always a reference to the model we
        # want to save.
        assert _model_unwrap(model) is self.model, "internal model should be a reference to self.model"

        # Determine the new best metric / best model checkpoint
        if metrics is not None and self.args.metric_for_best_model is not None:
            metric_to_check = self.args.metric_for_best_model
            if not metric_to_check.startswith("eval_"):
                metric_to_check = f"eval_{metric_to_check}"
            metric_value = metrics[metric_to_check]

            operator = np.greater if self.args.greater_is_better else np.less
            if (
                self.state.best_metric is None
                or self.state.best_model_checkpoint is None
                or operator(metric_value, self.state.best_metric)
            ):
                output_dir = self.args.output_dir
                self.state.best_metric = metric_value
                self.state.best_model_checkpoint = output_dir

                # Only save model when it is the best one
                self.save_model(output_dir)
                if self.deepspeed:
                    self.deepspeed.save_checkpoint(output_dir)

                # Save optimizer and scheduler
                if self.sharded_dpp:
                    self.optimizer.consolidate_state_dict()

                if is_torch_tpu_available():
                    xm.rendezvous("saving_optimizer_states")
                    xm.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
                    with warnings.catch_warnings(record=True) as caught_warnings:
                        xm.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
                        reissue_pt_warnings(caught_warnings)
                elif self.is_world_process_zero() and not self.deepspeed:
                    # deepspeed.save_checkpoint above saves model/optim/sched
                    torch.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
                    with warnings.catch_warnings(record=True) as caught_warnings:
                        torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
                    reissue_pt_warnings(caught_warnings)

                # Save the Trainer state
                if self.is_world_process_zero():
                    self.state.save_to_json(os.path.join(output_dir, "trainer_state.json"))
        else:
            # Save model checkpoint
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            if self.hp_search_backend is not None and trial is not None:
                if self.hp_search_backend == HPSearchBackend.OPTUNA:
                    run_id = trial.number
                else:
                    from ray import tune

                    run_id = tune.get_trial_id()
                run_name = self.hp_name(trial) if self.hp_name is not None else f"run-{run_id}"
                output_dir = os.path.join(self.args.output_dir, run_name, checkpoint_folder)
            else:
                output_dir = os.path.join(self.args.output_dir, checkpoint_folder)

                self.store_flos()

            self.save_model(output_dir)
            if self.deepspeed:
                self.deepspeed.save_checkpoint(output_dir)

            # Save optimizer and scheduler
            if self.sharded_dpp:
                self.optimizer.consolidate_state_dict()

            if is_torch_tpu_available():
                xm.rendezvous("saving_optimizer_states")
                xm.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
                with warnings.catch_warnings(record=True) as caught_warnings:
                    xm.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
                    reissue_pt_warnings(caught_warnings)
            elif self.is_world_process_zero() and not self.deepspeed:
                # deepspeed.save_checkpoint above saves model/optim/sched
                torch.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
                with warnings.catch_warnings(record=True) as caught_warnings:
                    torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
                reissue_pt_warnings(caught_warnings)


            # Save the Trainer state
            if self.is_world_process_zero():
                self.state.save_to_json(os.path.join(output_dir, "trainer_state.json"))

            # Maybe delete some older checkpoints.
            if self.is_world_process_zero():
                self._rotate_checkpoints(use_mtime=True)

    def _maybe_log_save_evaluate(self, tr_loss, model, trial, epoch, tr_pos_sim, tr_neg_sim, tr_others):
        if self.control.should_log:
            logs: Dict[str, float] = {}
            tr_loss_scalar = tr_loss.item()
            # reset tr_loss to zero
            tr_loss -= tr_loss

            logs["loss"] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            # backward compatibility for pytorch schedulers
            logs["learning_rate"] = (
                self.lr_scheduler.get_last_lr()[0]
                if version.parse(torch.__version__) >= version.parse("1.4")
                else self.lr_scheduler.get_lr()[0]
            )
            self._total_loss_scalar += tr_loss_scalar

            tr_pos_sim_scalar = tr_pos_sim.item()
            tr_neg_sim_scalar = tr_neg_sim.item()
            tr_pos_sim -= tr_pos_sim
            tr_neg_sim -= tr_neg_sim
            logs["pos_sim"] = round(tr_pos_sim_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            logs["neg_sim"] = round(tr_neg_sim_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            self._total_pos_sim_scalar += tr_pos_sim_scalar
            self._total_neg_sim_scalar += tr_neg_sim_scalar
            for key in tr_others:
                tr_scalar = tr_others[key].item()
                tr_others[key] -= tr_others[key]
                logs[key] = round(tr_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
                self._total_others_scalar[key] += tr_scalar

            self._globalstep_last_logged = self.state.global_step
            self.log(logs)

        metrics = None
        if self.control.should_evaluate:
            metrics = self.evaluate()
            self._report_to_hp_search(trial, epoch, metrics)

        if self.control.should_save:
            self._save_checkpoint(model, trial, metrics=metrics)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)

    # ---- Crash-resume (--resume_dir / --resume_save_steps). Unused when --resume_dir is not set. ----
    # Files of the best-by-dev checkpoint (written by _save_checkpoint) that are snapshotted with each state.
    _RESUME_BEST_FILES = (WEIGHTS_NAME, "config.json", "trainer_state.json")
    # Run arguments (keys of _resume_run_args) that may differ between the run that saved a state and the one resuming it.
    _RESUME_ARGS_MAY_DIFFER = (
        "training.logging_dir", "training.run_name", "training.resume_dir", "training.resume_save_steps",
        "training.resume_lock_timeout_min", "training.resume_max_save_failures", "data.preprocessing_num_workers",
    )

    def _resume_run_args(self, max_steps):
        """Flat dict of everything that defines the run; a state is only resumed by a run with the same values."""
        run_args = {f"training.{k}": v for k, v in self.args.to_dict().items()}
        run_args.update({f"model.{k}": v for k, v in vars(self.model_args).items()})
        run_args.update({f"data.{k}": v for k, v in vars(self.data_args).items()})
        run_args.update({"derived.max_steps": max_steps, "derived.num_train_examples": len(self.train_dataset)})
        train_file = self.data_args.train_file
        if train_file is not None:
            size = os.path.getsize(train_file)
            digest = hashlib.sha256()
            with open(train_file, "rb") as f:
                digest.update(f.read(1 << 20))
                f.seek(max(0, size - (1 << 20)))
                digest.update(f.read())
            run_args["derived.train_file_bytes"] = size
            run_args["derived.train_file_first_last_mb_sha256"] = digest.hexdigest()
        return run_args

    def _resume_lock_path(self):
        return os.path.join(self.args.resume_dir, "LOCK")

    def _resume_write_lock(self):
        """(Re)write the lock with this process as holder and a fresh heartbeat (atomic replace)."""
        lock = {"host": socket.gethostname(), "pid": os.getpid(), "heartbeat": time.time(),
                "heartbeat_utc": datetime.utcnow().isoformat(timespec="seconds")}
        tmp = f"{self._resume_lock_path()}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(lock, f)
        os.replace(tmp, self._resume_lock_path())

    def _resume_acquire(self):
        """Fail fast before touching any state: dirs writable, run not finished (DONE), no other live process."""
        resume_dir = self.args.resume_dir
        for d in (resume_dir, self.args.output_dir):
            probe = os.path.join(d, f".write-probe-{socket.gethostname()}-{os.getpid()}")
            try:
                os.makedirs(d, exist_ok=True)
                with open(probe, "w") as f:
                    f.write("probe\n")
                os.remove(probe)
            except OSError:
                logger.exception(f"[resume] {d} is not writable; refusing to start (the run could not save its state).")
                raise
        done = os.path.join(resume_dir, "DONE")
        if os.path.exists(done):
            with open(done) as f:
                info = f.read().strip()
            raise RuntimeError(
                f"[resume] {done} exists ({info}): this run already finished training. Refusing to resume or to train "
                f"again into {self.args.output_dir}; use a new output/resume dir."
            )
        lock_path = self._resume_lock_path()
        if not os.path.exists(lock_path):
            try:  # O_EXCL: of two processes starting at the same moment, only one creates the lock
                os.close(os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            except FileExistsError:
                raise RuntimeError(f"[resume] Another process created {lock_path} at the same moment; refusing to start.")
            self._resume_write_lock()
            logger.warning(f"[resume] Took lock {lock_path} (host {socket.gethostname()}, pid {os.getpid()}).")
            return
        try:
            with open(lock_path) as f:
                lock = json.load(f)
            host, pid, age_min = lock["host"], int(lock["pid"]), (time.time() - float(lock["heartbeat"])) / 60
        except Exception:
            logger.exception(f"[resume] Lock {lock_path} is unreadable; refusing to start. Delete it by hand once "
                             f"no other process uses {resume_dir}.")
            raise
        if host == socket.gethostname():  # same host: the holder's PID decides
            live = pid != os.getpid() and self._pid_alive(pid)
            why = f"holder pid {pid} on this host ({host}) is {'alive' if live else 'gone'}, heartbeat {age_min:.1f} min ago"
        else:  # other host: only the heartbeat (written at load and at each save) can tell
            live = age_min < self.args.resume_lock_timeout_min
            why = (f"holder is host {host} pid {pid}, heartbeat {age_min:.1f} min ago "
                   f"(--resume_lock_timeout_min {self.args.resume_lock_timeout_min})")
        if live:
            raise RuntimeError(f"[resume] {resume_dir} is in use by another process: {why}. Refusing to start a second instance.")
        logger.warning(f"[resume] Taking over stale lock {lock_path}: {why}.")
        self._resume_write_lock()
        # Two processes may take over the same stale lock; os.replace lets the last writer win. Re-read it.
        with open(lock_path) as f:
            lock = json.load(f)
        if (lock.get("host"), lock.get("pid")) != (socket.gethostname(), os.getpid()):
            raise ResumeLockLost(
                f"[resume] Took over stale lock {lock_path}, but it now belongs to host {lock.get('host')} pid "
                f"{lock.get('pid')}: another process took it at the same moment. Refusing to start a second instance."
            )

    @staticmethod
    def _pid_alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True  # exists, owned by another user
        return True

    def _resume_heartbeat(self):
        """At each save: make sure the lock is still ours, then refresh its heartbeat."""
        lock_path = self._resume_lock_path()
        if os.path.exists(lock_path):
            with open(lock_path) as f:
                lock = json.load(f)
            if (lock.get("host"), lock.get("pid")) != (socket.gethostname(), os.getpid()):
                raise ResumeLockLost(
                    f"[resume] Lock {lock_path} now belongs to host {lock.get('host')} pid {lock.get('pid')}: another "
                    f"process took over {self.args.resume_dir}; stopping this one so that only one process writes it."
                )
        else:
            logger.warning(f"[resume] Lock {lock_path} disappeared; recreating it for this process.")
        self._resume_write_lock()

    def _save_resume_state(self, epoch, step, epoch_start_cpu_rng, accumulators, max_steps):
        resume_dir = self.args.resume_dir
        final_dir = os.path.join(resume_dir, f"state-{self.state.global_step}")
        tmp_dir = os.path.join(resume_dir, f"tmp-state-{self.state.global_step}")
        prev = getattr(self, "_resume_last_saved", None)  # (state dir, best_metric) of the last committed state
        start = time.time()
        # torch 1.7.1's default zip writer aborts the process (SIGABRT, nothing logged) on a write error;
        # the legacy format raises a Python exception instead, which is logged below.
        save = lambda obj, name: torch.save(obj, os.path.join(tmp_dir, name), _use_new_zipfile_serialization=False)
        try:
            self._resume_heartbeat()
            need = 4 * sum(t.numel() * t.element_size() for t in self.model.state_dict().values())  # model, Adam, best
            free = shutil.disk_usage(resume_dir).free
            if free < need:
                raise RuntimeError(f"[resume] Only {free / 2**30:.1f} GiB free in {resume_dir}; a state needs about "
                                   f"{need / 2**30:.1f} GiB.")
            if os.path.exists(tmp_dir):
                logger.warning(f"[resume] Removing leftover partial state {tmp_dir}")
                shutil.rmtree(tmp_dir)
            os.makedirs(tmp_dir)

            self.store_flos()
            save(self.model.state_dict(), "model.pt")
            save(self.optimizer.state_dict(), "optimizer.pt")
            self.state.save_to_json(os.path.join(tmp_dir, "trainer_state.json"))
            rng = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                # CPU RNG state right before this epoch's DataLoader iterator was created (it drives the shuffle).
                "epoch_start_cpu": epoch_start_cpu_rng,
            }
            if rng["cuda"] is None:
                logger.warning("[resume] CUDA is not available: this state has no CUDA RNG state.")
            save({
                "scheduler": self.lr_scheduler.state_dict(),
                "scaler": self.scaler.state_dict() if self.use_amp else None,
                "rng": rng,
                "epoch": epoch,
                "step": step,
                "accumulators": accumulators,
                "run_args": self._resume_run_args(max_steps),
            }, "extra.pt")

            best = self.state.best_model_checkpoint
            if best is not None:
                os.makedirs(os.path.join(tmp_dir, "best"))
                for name in self._RESUME_BEST_FILES:
                    dst = os.path.join(tmp_dir, "best", name)
                    if prev is not None and prev[1] == self.state.best_metric:
                        # Best unchanged since the previous state: hard-link its snapshot instead of copying ~1 GB.
                        try:
                            os.link(os.path.join(prev[0], "best", name), dst)
                            continue
                        except OSError:
                            logger.exception(f"[resume] Hard link of best snapshot {name} from {prev[0]} failed; copying from {best} instead.")
                    shutil.copy2(os.path.join(best, name), dst)

            # File sizes, checked at load.
            manifest = {}
            for root, _, files in os.walk(tmp_dir):
                for name in files:
                    path = os.path.join(root, name)
                    manifest[os.path.relpath(path, tmp_dir)] = os.path.getsize(path)
            with open(os.path.join(tmp_dir, "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=1)

            # Commit: the rename is atomic, so a state-* dir is always complete.
            os.rename(tmp_dir, final_dir)
        except ResumeLockLost:
            self._resume_save_seconds += time.time() - start
            logger.exception(f"[resume] Not saving the state at global_step {self.state.global_step}: lock lost; stopping.")
            raise
        except Exception:
            # A failed save must not kill a healthy run: drop the partial state, keep the last good one, train on.
            self._resume_save_seconds += time.time() - start
            self._resume_save_failures += 1
            n, cap = self._resume_save_failures, self.args.resume_max_save_failures
            logger.exception(
                f"[resume] Save of the state at global_step {self.state.global_step} failed ({n}/{cap} consecutive "
                f"failures, --resume_max_save_failures); last good state kept: "
                f"{prev[0] if prev is not None else 'none (no state saved yet)'}."
            )
            try:
                if os.path.exists(tmp_dir):
                    shutil.rmtree(tmp_dir)
                    logger.warning(f"[resume] Removed partial state {tmp_dir}.")
            except Exception:
                logger.exception(f"[resume] Could not remove partial state {tmp_dir}; it is removed at the next load.")
            if n >= cap:
                raise RuntimeError(f"[resume] {n} consecutive resume-state saves failed (--resume_max_save_failures "
                                   f"{cap}); stopping the run (see the errors above).")
            logger.warning(f"[resume] Training continues without a state for global_step {self.state.global_step}; "
                           f"the next save is retried at the next --resume_save_steps multiple.")
            return
        self._resume_save_failures = 0
        self._resume_last_saved = (final_dir, self.state.best_metric)
        # Drop older states. A failure here only leaves an extra (older) state; the latest one is used at load.
        try:
            for name in os.listdir(resume_dir):
                path = os.path.join(resume_dir, name)
                if name.startswith("state-") and path != final_dir:
                    shutil.rmtree(path)
        except Exception:
            logger.exception(f"[resume] Could not remove older states in {resume_dir} after saving {final_dir}; "
                             f"continuing (the latest state is used at load).")
        elapsed = time.time() - start
        self._resume_save_seconds += elapsed
        logger.info(
            f"[resume] Saved state at global_step {self.state.global_step} (epoch {epoch}, batch {step}) "
            f"to {final_dir} in {elapsed:.1f}s; best_metric={self.state.best_metric}"
        )

    def _set_rng_states(self, rng):
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch_cpu"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            logger.warning("[resume] The state has no CUDA RNG state (saved without CUDA); CUDA RNG not restored, "
                           "so dropout after the resume differs from an uninterrupted run.")

    def _resume_finish(self):
        """After training ended: mark the run DONE (a later start on this resume_dir raises), drop states, release lock."""
        resume_dir = self.args.resume_dir
        try:
            with open(os.path.join(resume_dir, "DONE"), "w") as f:
                f.write(f"training finished at global_step {self.state.global_step}, best_metric {self.state.best_metric}, "
                        f"{datetime.utcnow().isoformat(timespec='seconds')}Z, host {socket.gethostname()} pid {os.getpid()}\n")
            removed = []
            for name in sorted(os.listdir(resume_dir)):
                if name.startswith("state-") or name.startswith("tmp-state-"):
                    shutil.rmtree(os.path.join(resume_dir, name))
                    removed.append(name)
            os.remove(self._resume_lock_path())
            logger.warning(f"[resume] Training finished: wrote {resume_dir}/DONE, removed {removed}, released the lock.")
        except Exception:
            logger.exception(f"[resume] Cleanup of {resume_dir} after training failed; leftovers need manual removal. "
                             f"Continuing: training itself finished.")

    def _load_resume_state(self, steps_in_epoch, max_steps):
        """Restore the latest state in --resume_dir. Returns None (fresh start) if there is none."""
        resume_dir = self.args.resume_dir
        self._resume_acquire()
        names = os.listdir(resume_dir)
        for name in names:
            if name.startswith("tmp-state-"):
                logger.warning(f"[resume] Removing partial state {os.path.join(resume_dir, name)} (interrupted save)")
                shutil.rmtree(os.path.join(resume_dir, name))
        states = sorted((n for n in names if n.startswith("state-")), key=lambda n: int(n[len("state-"):]))
        if not states:
            logger.warning(f"[resume] No saved state in {resume_dir}: starting training from scratch.")
            return None
        state_dir = os.path.join(resume_dir, states[-1])
        if len(states) > 1:
            logger.warning(f"[resume] Several states in {resume_dir} ({states}); using the latest, {state_dir}")

        start_over = f"Refusing to start over silently: inspect it, then delete {resume_dir} to train from scratch."
        try:
            with open(os.path.join(state_dir, "manifest.json")) as f:
                manifest = json.load(f)
        except Exception:
            logger.exception(f"[resume] {state_dir}/manifest.json is missing or unreadable (incomplete state, or "
                             f"written by older code). {start_over}")
            raise
        bad = [f"{n} ({size} bytes in manifest, found "
               f"{os.path.getsize(os.path.join(state_dir, n)) if os.path.isfile(os.path.join(state_dir, n)) else 'none'})"
               for n, size in manifest.items()
               if not os.path.isfile(os.path.join(state_dir, n)) or os.path.getsize(os.path.join(state_dir, n)) != size]
        try:
            state = TrainerState.load_from_json(os.path.join(state_dir, "trainer_state.json"))
        except Exception:
            logger.exception(f"[resume] {state_dir}/trainer_state.json is missing or corrupt; cannot resume. {start_over}")
            raise
        required = ["model.pt", "optimizer.pt", "extra.pt", "trainer_state.json"]
        if state.best_model_checkpoint is not None:
            required += [os.path.join("best", n) for n in self._RESUME_BEST_FILES]
            if os.path.abspath(state.best_model_checkpoint) != os.path.abspath(self.args.output_dir):
                bad.append(f"best_model_checkpoint {state.best_model_checkpoint} != --output_dir {self.args.output_dir}")
        bad += [f"{n} (not in manifest)" for n in required if n not in manifest]
        if bad:
            raise RuntimeError(f"[resume] State {state_dir} is not usable: {bad}. {start_over}")
        try:
            extra = torch.load(os.path.join(state_dir, "extra.pt"))
            if "run_args" not in extra:
                raise ValueError(f"[resume] {state_dir}/extra.pt has no run_args (written by older code); "
                                 f"its compatibility with this run cannot be checked.")
            saved, current, absent = extra["run_args"], self._resume_run_args(max_steps), "<absent>"
            diff = [f"{k}: saved {saved.get(k, absent)!r}, now {current.get(k, absent)!r}"
                    for k in sorted(set(saved) | set(current))
                    if k not in self._RESUME_ARGS_MAY_DIFFER and saved.get(k, absent) != current.get(k, absent)]
            if diff:
                raise ValueError(f"[resume] State {state_dir} was saved by a run with different arguments; refusing to "
                                 f"resume. Differing fields:\n    " + "\n    ".join(diff))
            self.model.load_state_dict(torch.load(os.path.join(state_dir, "model.pt"), map_location="cpu"))
            self.optimizer.load_state_dict(torch.load(os.path.join(state_dir, "optimizer.pt"), map_location="cpu"))
            self.lr_scheduler.load_state_dict(extra["scheduler"])
            if self.use_amp:
                self.scaler.load_state_dict(extra["scaler"])
        except Exception:
            logger.exception(f"[resume] Failed to load state from {state_dir}; not starting over.")
            raise
        self.state = state

        # The best checkpoint in output_dir may have been overwritten (or half-written) after this state was
        # saved; put back the snapshot that matches state.best_metric.
        best = self.state.best_model_checkpoint
        if best is not None:
            os.makedirs(best, exist_ok=True)
            for name in self._RESUME_BEST_FILES:
                shutil.copy2(os.path.join(state_dir, "best", name), os.path.join(best, name))
            for name in ("optimizer.pt", "scheduler.pt"):
                if os.path.isfile(os.path.join(best, name)):
                    os.remove(os.path.join(best, name))
                    logger.warning(
                        f"[resume] Removed {os.path.join(best, name)}: it may belong to a step after the resumed "
                        f"state; it is rewritten at the next new best."
                    )
        self._resume_last_saved = (state_dir, self.state.best_metric)

        epoch, step = extra["epoch"], extra["step"]
        if step + 1 >= steps_in_epoch:
            resume_epoch, skip = epoch + 1, 0
        else:
            resume_epoch, skip = epoch, step + 1
        logger.warning(
            f"[resume] Resumed from {state_dir}: global_step={self.state.global_step}, epoch={self.state.epoch:.4f}, "
            f"best_metric={self.state.best_metric}, best_model_checkpoint={best}; continuing in epoch "
            f"{resume_epoch} after skipping {skip} batches."
        )
        return {"epoch": resume_epoch, "skip": skip, "rng": extra["rng"], "accumulators": extra["accumulators"]}

    def train(self, model_path: Optional[str] = None, trial: Union["optuna.Trial", Dict[str, Any]] = None):
        """
        Main training entry point.

        Args:
            model_path (:obj:`str`, `optional`):
                Local path to the model if the model to train has been instantiated from a local path. If present,
                training will resume from the optimizer/scheduler states loaded here.
            trial (:obj:`optuna.Trial` or :obj:`Dict[str, Any]`, `optional`):
                The trial run or the hyperparameter dictionary for hyperparameter search.
        
        The main difference between ours and Huggingface's original implementation is that we 
        also load model_args when reloading best checkpoints for evaluation.
        """
        # This might change the seed so needs to run first.
        self._hp_search_setup(trial)

        # Model re-init
        if self.model_init is not None:
            # Seed must be set before instantiating the model when using model_init.
            set_seed(self.args.seed)

            model = self.call_model_init(trial)
            if not self.is_model_parallel:
                model = model.to(self.args.device)

            self.model = model
            self.model_wrapped = model

            # Reinitializes optimizer and scheduler
            self.optimizer, self.lr_scheduler = None, None

        # Keeping track whether we can can len() on the dataset or not
        train_dataset_is_sized = isinstance(self.train_dataset, collections.abc.Sized)
        
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()

        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        if train_dataset_is_sized:
            num_update_steps_per_epoch = len(train_dataloader) // self.args.gradient_accumulation_steps
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            if self.args.max_steps > 0:
                max_steps = self.args.max_steps
                num_train_epochs = self.args.max_steps // num_update_steps_per_epoch + int(
                    self.args.max_steps % num_update_steps_per_epoch > 0
                )
            else:
                max_steps = math.ceil(self.args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(self.args.num_train_epochs)
        else:
            # see __init__. max_steps is set when the dataset has no __len__
            max_steps = self.args.max_steps
            num_train_epochs = 1
            num_update_steps_per_epoch = max_steps

        if self.args.deepspeed:
            model, optimizer, lr_scheduler = init_deepspeed(self, num_training_steps=max_steps)
            self.model = model.module
            self.model_wrapped = model  # will get further wrapped in DDP
            self.deepspeed = model  # DeepSpeedEngine object
            self.optimizer = optimizer
            self.lr_scheduler = lr_scheduler
        else:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        self.state = TrainerState()
        self.state.is_hyper_param_search = trial is not None

        # Check if saved optimizer or scheduler states exist
        self._load_optimizer_and_scheduler(model_path)

        model = self.model_wrapped

        # Mixed precision training with apex (torch < 1.6)
        if self.use_apex:
            model, self.optimizer = amp.initialize(model, self.optimizer, opt_level=self.args.fp16_opt_level)

        # Multi-gpu training (should be after apex fp16 initialization)
        if self.args.n_gpu > 1:
            model = torch.nn.DataParallel(model)

        # Distributed training (should be after apex fp16 initialization)
        if self.sharded_dpp:
            model = ShardedDDP(model, self.optimizer)
        elif self.args.local_rank != -1:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.args.local_rank],
                output_device=self.args.local_rank,
                find_unused_parameters=(
                    not getattr(model.config, "gradient_checkpointing", False)
                    if isinstance(model, PreTrainedModel)
                    else True
                ),
            )
            # find_unused_parameters breaks checkpointing as per
            # https://github.com/huggingface/transformers/pull/4659#issuecomment-643356021

        # for the rest of this function `model` is the outside model, whether it was wrapped or not
        if model is not self.model:
            self.model_wrapped = model

        # important: at this point:
        # self.model         is the Transformers Model
        # self.model_wrapped is DDP(Transformers Model), DDP(Deepspeed(Transformers Model)), etc.

        # Train!
        if is_torch_tpu_available():
            total_train_batch_size = self.args.train_batch_size * xm.xrt_world_size()
        else:
            total_train_batch_size = (
                self.args.train_batch_size
                * self.args.gradient_accumulation_steps
                * (torch.distributed.get_world_size() if self.args.local_rank != -1 else 1)
            )

        num_examples = (
            self.num_examples(train_dataloader)
            if train_dataset_is_sized
            else total_train_batch_size * self.args.max_steps
        )

        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples}")
        logger.info(f"  Num Epochs = {num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {self.args.per_device_train_batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {self.args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_steps}")

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0

        # Check if continuing training from a checkpoint
        if model_path and os.path.isfile(os.path.join(model_path, "trainer_state.json")):
            self.state = TrainerState.load_from_json(os.path.join(model_path, "trainer_state.json"))
            epochs_trained = self.state.global_step // num_update_steps_per_epoch
            if not self.args.ignore_data_skip:
                steps_trained_in_current_epoch = self.state.global_step % (num_update_steps_per_epoch)
                steps_trained_in_current_epoch *= self.args.gradient_accumulation_steps
            else:
                steps_trained_in_current_epoch = 0

            logger.info("  Continuing training from checkpoint, will skip to saved global_step")
            logger.info(f"  Continuing training from epoch {epochs_trained}")
            logger.info(f"  Continuing training from global step {self.state.global_step}")
            if not self.args.ignore_data_skip:
                logger.info(
                    f"  Will skip the first {epochs_trained} epochs then the first {steps_trained_in_current_epoch} "
                    "batches in the first epoch."
                )

        resume = None
        self._resume_save_failures, self._resume_save_seconds = 0, 0.0  # consecutive failed saves; seconds saving
        if self.args.resume_dir is not None:
            resume = self._load_resume_state(len(train_dataloader), max_steps)
            if resume is not None:
                epochs_trained, steps_trained_in_current_epoch = resume["epoch"], resume["skip"]
        resumed_from_step = self.state.global_step  # 0 unless resumed; steps before it were run by an earlier process

        # Update the references
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        self.state.trial_name = self.hp_name(trial) if self.hp_name is not None else None
        self.state.trial_params = hp_params(trial) if trial is not None else None
        # This should be the same if the state has been saved but in case the training arguments changed, it's safer
        # to set this after the load.
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        tr_loss = torch.tensor(0.0).to(self.args.device)
        tr_pos_sim = torch.tensor(0.0).to(self.args.device)
        tr_neg_sim = torch.tensor(0.0).to(self.args.device)
        tr_others = {'electra_acc': torch.tensor(0.0).to(self.args.device), 'electra_rep_acc': torch.tensor(0.0).to(self.args.device), 'electra_fix_acc': torch.tensor(0.0).to(self.args.device)}
        # _total_loss_scalar is updated everytime .item() has to be called on tr_loss and stores the sum of all losses
        self._total_loss_scalar = 0.0
        self._total_pos_sim_scalar = 0.0
        self._total_neg_sim_scalar = 0.0
        self._total_others_scalar = {'electra_acc': 0.0, 'electra_rep_acc': 0.0, 'electra_fix_acc': 0.0}
        self._globalstep_last_logged = 0
        if resume is not None:
            acc = resume["accumulators"]
            tr_loss.fill_(acc["tr_loss"])
            tr_pos_sim.fill_(acc["tr_pos_sim"])
            tr_neg_sim.fill_(acc["tr_neg_sim"])
            for key in tr_others:
                tr_others[key].fill_(acc["tr_others"][key])
            for name in ("_total_loss_scalar", "_total_pos_sim_scalar", "_total_neg_sim_scalar",
                         "_total_others_scalar", "_globalstep_last_logged"):
                setattr(self, name, acc[name])
        self._total_flos = self.state.total_flos
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(self.args, self.state, self.control)

        # Skip the first epochs_trained epochs to get the random state of the dataloader at the right point.
        # (Not with --resume_dir: the saved RNG states are restored instead, and this loop would collate a batch
        # before tokenizer.custom_mlm_prob is set below, which raises AttributeError.)
        if not self.args.ignore_data_skip and resume is None:
            for epoch in range(epochs_trained):
                # We just need to begin an iteration to create the randomization of the sampler.
                for _ in train_dataloader:
                    break
        self.tokenizer.custom_mlm_prob = self.model_args.masking_ratio
        for epoch in range(epochs_trained, num_train_epochs):
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)
            epoch_iterator = train_dataloader

            # Reset the past mems state at the beginning of each epoch if necessary.
            if self.args.past_index >= 0:
                self._past = None

            steps_in_epoch = len(train_dataloader) if train_dataset_is_sized else self.args.max_steps
            self.control = self.callback_handler.on_epoch_begin(self.args, self.state, self.control)

            assert train_dataset_is_sized, "currently we only support sized dataloader!"

            inputs = None
            last_inputs = None
            if resume is not None and epoch == epochs_trained:
                if steps_trained_in_current_epoch > 0:
                    # Same CPU RNG as when this epoch began, so the sampler draws the same permutation.
                    torch.set_rng_state(resume["rng"]["epoch_start_cpu"])
                else:
                    self._set_rng_states(resume["rng"])
            epoch_start_cpu_rng = torch.get_rng_state()  # read-only; consumes no randomness
            for step, inputs in enumerate(epoch_iterator):
                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if steps_trained_in_current_epoch == 0 and resume is not None:
                        # Skipped batches were collated (masking used RNG); restore the RNG as saved.
                        self._set_rng_states(resume["rng"])
                    continue

                if (step + 1) % self.args.gradient_accumulation_steps == 0:
                    self.control = self.callback_handler.on_step_begin(self.args, self.state, self.control)

                if ((step + 1) % self.args.gradient_accumulation_steps != 0) and self.args.local_rank != -1:
                    # Avoid unnecessary DDP synchronization since there will be no backward pass on this example.
                    with model.no_sync():
                        tr_loss += self.training_step(model, inputs)
                else:
                    tr_loss += self.training_step(model, inputs)
                tr_pos_sim += model.sim.pos_avg
                tr_neg_sim += model.sim.neg_avg
                tr_others["electra_acc"] += model.electra_acc
                tr_others["electra_rep_acc"] += model.electra_rep_acc
                tr_others["electra_fix_acc"] += model.electra_fix_acc
                self._total_flos += self.floating_point_ops(inputs)

                if (step + 1) % self.args.gradient_accumulation_steps == 0 or (
                    # last step in epoch but step is always smaller than gradient_accumulation_steps
                    steps_in_epoch <= self.args.gradient_accumulation_steps
                    and (step + 1) == steps_in_epoch
                ):
                    # Gradient clipping
                    if self.args.max_grad_norm is not None and self.args.max_grad_norm > 0 and not self.deepspeed:
                        # deepspeed does its own clipping

                        if self.use_amp:
                            # AMP: gradients need unscaling
                            self.scaler.unscale_(self.optimizer)

                        if hasattr(self.optimizer, "clip_grad_norm"):
                            # Some optimizers (like the sharded optimizer) have a specific way to do gradient clipping
                            self.optimizer.clip_grad_norm(self.args.max_grad_norm)
                        else:
                            # Revert to normal clipping otherwise, handling Apex or full precision
                            torch.nn.utils.clip_grad_norm_(
                                amp.master_params(self.optimizer) if self.use_apex else model.parameters(),
                                self.args.max_grad_norm,
                            )

                    # Optimizer step
                    if is_torch_tpu_available():
                        xm.optimizer_step(self.optimizer)
                    elif self.use_amp:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    
                    self.lr_scheduler.step()

                    model.zero_grad()

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch
                    self.control = self.callback_handler.on_step_end(self.args, self.state, self.control)

                    self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, tr_pos_sim=tr_pos_sim, tr_neg_sim=tr_neg_sim, tr_others=tr_others)

                    if (
                        self.args.resume_save_steps > 0
                        and self.state.global_step % self.args.resume_save_steps == 0
                        and not self.control.should_training_stop  # nothing left to resume at the last step
                    ):
                        accumulators = {
                            "tr_loss": tr_loss.item(),
                            "tr_pos_sim": tr_pos_sim.item(),
                            "tr_neg_sim": tr_neg_sim.item(),
                            "tr_others": {key: value.item() for key, value in tr_others.items()},
                            "_total_loss_scalar": self._total_loss_scalar,
                            "_total_pos_sim_scalar": self._total_pos_sim_scalar,
                            "_total_neg_sim_scalar": self._total_neg_sim_scalar,
                            "_total_others_scalar": dict(self._total_others_scalar),
                            "_globalstep_last_logged": self._globalstep_last_logged,
                        }
                        self._save_resume_state(epoch, step, epoch_start_cpu_rng, accumulators, max_steps)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break

            self.control = self.callback_handler.on_epoch_end(self.args, self.state, self.control)
            self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, tr_pos_sim=tr_pos_sim, tr_neg_sim=tr_neg_sim, tr_others=tr_others)

            if self.args.tpu_metrics_debug or self.args.debug:
                if is_torch_tpu_available():
                    # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                    xm.master_print(met.metrics_report())
                else:
                    logger.warning(
                        "You enabled PyTorch/XLA debug metrics but you don't have a TPU "
                        "configured. Check your training configuration if this is unexpected."
                    )
            if self.control.should_training_stop:
                break

        if self.args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")
        if self.args.load_best_model_at_end and self.state.best_model_checkpoint is not None:
            logger.info(
                f"Loading best model from {self.state.best_model_checkpoint} (score: {self.state.best_metric})."
            )
            if isinstance(self.model, PreTrainedModel):
                self.model = self.model.from_pretrained(self.state.best_model_checkpoint, model_args=self.model_args)
                if not self.is_model_parallel:
                    self.model = self.model.to(self.args.device)
            else:
                state_dict = torch.load(os.path.join(self.state.best_model_checkpoint, WEIGHTS_NAME))
                self.model.load_state_dict(state_dict)

            if self.deepspeed:
                self.deepspeed.load_checkpoint(
                    self.state.best_model_checkpoint, load_optimizer_states=False, load_lr_scheduler_states=False
                )

        if self.args.resume_dir is not None:
            self._resume_finish()

        metrics = speed_metrics("train", start_time, self.state.max_steps)
        if self.args.resume_dir is not None:
            # Upstream's train_samples_per_second divides ALL steps by this process's runtime; after a resume only
            # global_step - resumed_from_step steps ran in it.
            steps_run = self.state.global_step - resumed_from_step
            metrics["resumed_from_step"] = resumed_from_step
            metrics["train_steps_this_process"] = steps_run
            metrics["train_steps_per_second_this_process"] = round(steps_run / metrics["train_runtime"], 3)
            metrics["resume_save_seconds_total"] = round(self._resume_save_seconds, 1)  # this process, incl. failed saves
        if self._total_flos is not None:
            self.store_flos()
            metrics["total_flos"] = self.state.total_flos
        self.log(metrics)

        self.control = self.callback_handler.on_train_end(self.args, self.state, self.control)
        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        self._total_pos_sim_scalar += tr_pos_sim.item()
        self._total_neg_sim_scalar += tr_neg_sim.item()

        for key in tr_others:
            self._total_others_scalar[key] += tr_others[key].item()

        return TrainOutput(self.state.global_step, self._total_loss_scalar / self.state.global_step, metrics)