"""
3-Phase HPO runner for TinyRecursiveModel.

Usage
-----
  # Run all three phases sequentially (recommended for a single Kaggle session):
  python hpo/hpo_run.py --phase all

  # Run individual phases (useful for resuming after a Kaggle timeout):
  python hpo/hpo_run.py --phase 1   # Random search  (20-30 trials, ~3-4 h)
  python hpo/hpo_run.py --phase 2   # Bayesian/TPE   (30 trials,   ~5-6 h)
  python hpo/hpo_run.py --phase 3   # Full training with best config (~2 h)

  # Customise trial counts and data fraction:
  python hpo/hpo_run.py --phase 1 --n_trials 15 --subset 0.15

Phase details
-------------
  Phase 1  RandomSampler + MedianPruner, 2 epochs/trial, 20 % data
           → produces phase1_study.db and phase1_best.json
  Phase 2  TPESampler    + MedianPruner, 3 epochs/trial, 40 % data,
           ranges narrowed around Phase 1 best config
           → produces phase2_study.db and phase2_best.json
  Phase 3  Full train (20 epochs, 100 % data) with best Phase 2 config,
           using train.py via subprocess so Hydra/accelerate features are
           preserved. Best checkpoint saved to output_dir/hpo_best/.

Persistence
-----------
  Both studies are persisted in SQLite (phase1_study.db / phase2_study.db
  inside `storage_dir`).  If a session times out on Kaggle, re-run the same
  phase command — Optuna will resume from the last completed trial
  automatically.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

import optuna
import torch

# ── Ensure project root is on sys.path ──────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hpo.hpo_objective import build_objective
from hpo.search_spaces import get_fixed_arch_params, sample_phase1, sample_phase2

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_STORAGE_DIR  = "/kaggle/working/hpo_results"
DEFAULT_CACHE_DIR    = "/kaggle/working/cache"
DEFAULT_BATCH_SIZE   = 8     # fits on single T4 (16 GB) with max_len=512
DEFAULT_GRAD_CLIP    = 1.0

PHASE1_N_TRIALS      = 25
PHASE1_EPOCHS        = 2
PHASE1_SUBSET        = 0.20

PHASE2_N_TRIALS      = 30
PHASE2_EPOCHS        = 3
PHASE2_SUBSET        = 0.40


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_storage(storage_dir: str, db_name: str) -> str:
    os.makedirs(storage_dir, exist_ok=True)
    return f"sqlite:///{storage_dir}/{db_name}"


def _save_best(params: Dict[str, Any], path: str) -> None:
    with open(path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"[HPO] Best params saved → {path}")


def _load_best(path: str) -> Optional[Dict[str, Any]]:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def _print_top_trials(study: optuna.Study, n: int = 10) -> None:
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value)
    print(f"\n{'─'*60}")
    print(f"Top-{min(n, len(completed))} trials (val_loss ↑ better = lower):")
    print(f"{'─'*60}")
    for rank, t in enumerate(completed[:n], 1):
        print(f"  #{rank:02d}  trial={t.number:3d}  val_loss={t.value:.4f}  "
              f"lr={t.params.get('learning_rate', '?'):.2e}  "
              f"n_lat={t.params.get('n_latent_recursions', '?')}  "
              f"n_cyc={t.params.get('n_improvement_cycles', '?')}")
    print(f"{'─'*60}\n")


def _try_plot_importance(study: optuna.Study, out_dir: str, tag: str) -> None:
    try:
        import plotly
        fig = optuna.visualization.plot_param_importances(study)
        fig.write_html(os.path.join(out_dir, f"{tag}_importance.html"))
        fig2 = optuna.visualization.plot_optimization_history(study)
        fig2.write_html(os.path.join(out_dir, f"{tag}_history.html"))
        print(f"[HPO] Plots saved to {out_dir}/{tag}_*.html")
    except Exception as exc:
        print(f"[HPO] Skipping plots: {exc}")


# ── Phase 1: Random Search ────────────────────────────────────────────────────

def run_phase1(
    storage_dir:  str,
    cache_dir:    str,
    n_trials:     int   = PHASE1_N_TRIALS,
    n_epochs:     int   = PHASE1_EPOCHS,
    subset:       float = PHASE1_SUBSET,
    batch_size:   int   = DEFAULT_BATCH_SIZE,
    device:       Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Phase 1 — Broad random search.

    Returns the best hyperparameter dict found.
    """
    print("\n" + "═"*60)
    print("  PHASE 1 — Random Search")
    print(f"  n_trials={n_trials}  epochs/trial={n_epochs}  subset={subset:.0%}")
    print("═"*60)

    storage  = _make_storage(storage_dir, "phase1_study.db")
    sampler  = optuna.samplers.RandomSampler(seed=42)
    pruner   = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)

    study = optuna.create_study(
        study_name="trm_phase1",
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",
        load_if_exists=True,   # resume if interrupted
    )

    arch = get_fixed_arch_params()
    objective = build_objective(
        arch_params=arch,
        search_space_fn=sample_phase1,
        n_train_epochs=n_epochs,
        subset_fraction=subset,
        cache_dir=cache_dir,
        max_length=arch["max_seq_len"],
        generate_max_len=64,
        batch_size=batch_size,
        grad_clip=DEFAULT_GRAD_CLIP,
        device=device,
        phase_label="P1",
    )

    # Resume: only run remaining trials
    already_done = len([t for t in study.trials
                        if t.state == optuna.trial.TrialState.COMPLETE])
    remaining    = max(0, n_trials - already_done)
    print(f"[HPO] Already completed: {already_done}  |  Remaining: {remaining}")

    if remaining > 0:
        study.optimize(objective, n_trials=remaining, show_progress_bar=False)

    _print_top_trials(study)
    _try_plot_importance(study, storage_dir, "phase1")

    best = study.best_trial.params
    best_path = os.path.join(storage_dir, "phase1_best.json")
    _save_best(best, best_path)

    print(f"\n[Phase 1 DONE] Best val_loss={study.best_value:.4f}")
    print(f"[Phase 1 DONE] Best params: {best}")
    return best


# ── Phase 2: Bayesian/TPE ─────────────────────────────────────────────────────

def run_phase2(
    storage_dir:  str,
    cache_dir:    str,
    best_phase1:  Optional[Dict[str, Any]] = None,
    n_trials:     int   = PHASE2_N_TRIALS,
    n_epochs:     int   = PHASE2_EPOCHS,
    subset:       float = PHASE2_SUBSET,
    batch_size:   int   = DEFAULT_BATCH_SIZE,
    device:       Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Phase 2 — Bayesian optimisation (TPE) with narrowed search space.

    If `best_phase1` is None, tries to load phase1_best.json from storage_dir.
    """
    if best_phase1 is None:
        best_phase1 = _load_best(os.path.join(storage_dir, "phase1_best.json"))

    print("\n" + "═"*60)
    print("  PHASE 2 — Bayesian / TPE")
    print(f"  n_trials={n_trials}  epochs/trial={n_epochs}  subset={subset:.0%}")
    if best_phase1:
        print(f"  Narrowing around Phase 1 best: lr={best_phase1.get('learning_rate'):.2e}")
    print("═"*60)

    storage = _make_storage(storage_dir, "phase2_study.db")
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=8)
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)

    study = optuna.create_study(
        study_name="trm_phase2",
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",
        load_if_exists=True,
    )

    arch = get_fixed_arch_params()
    space_fn = partial(sample_phase2, best_params=best_phase1)
    objective = build_objective(
        arch_params=arch,
        search_space_fn=space_fn,
        n_train_epochs=n_epochs,
        subset_fraction=subset,
        cache_dir=cache_dir,
        max_length=arch["max_seq_len"],
        generate_max_len=64,
        batch_size=batch_size,
        grad_clip=DEFAULT_GRAD_CLIP,
        device=device,
        phase_label="P2",
    )

    already_done = len([t for t in study.trials
                        if t.state == optuna.trial.TrialState.COMPLETE])
    remaining    = max(0, n_trials - already_done)
    print(f"[HPO] Already completed: {already_done}  |  Remaining: {remaining}")

    if remaining > 0:
        study.optimize(objective, n_trials=remaining, show_progress_bar=False)

    _print_top_trials(study)
    _try_plot_importance(study, storage_dir, "phase2")

    best = study.best_trial.params
    best_path = os.path.join(storage_dir, "phase2_best.json")
    _save_best(best, best_path)

    print(f"\n[Phase 2 DONE] Best val_loss={study.best_value:.4f}")
    print(f"[Phase 2 DONE] Best params: {best}")
    return best


# ── Phase 3: Full Training ────────────────────────────────────────────────────

def run_phase3(
    storage_dir:  str,
    best_params:  Optional[Dict[str, Any]] = None,
    output_dir:   str = "/kaggle/working/hpo_results/best_checkpoint",
    num_epochs:   int = 20,
) -> None:
    """
    Phase 3 — Full training with the best config from Phase 2.

    Delegates to `train.py` via subprocess using Hydra overrides, so the full
    training pipeline (accelerate, WeightedSampler, early stopping, etc.)
    is used exactly as in production.

    `max_seq_len` is restored to 1024 for the full run.
    """
    if best_params is None:
        best_params = _load_best(os.path.join(storage_dir, "phase2_best.json"))
    if best_params is None:
        raise FileNotFoundError(
            "No phase2_best.json found. Run Phase 2 first or pass best_params."
        )

    print("\n" + "═"*60)
    print("  PHASE 3 — Full Training (best config)")
    print(f"  output_dir: {output_dir}")
    print(f"  params: {best_params}")
    print("═"*60)

    arch = get_fixed_arch_params()

    # Build Hydra overrides from best_params + arch_params
    overrides = [
        f"output_dir={output_dir}",
        f"num_epochs={num_epochs}",
        "max_length=1024",        # restore full sequence length for final run
        "batch_size=4",           # reduced batch for 1024-length sequences
        "use_weighted_sampler=true",
        "mixed_precision=fp16",
    ]

    # Map HPO params → Hydra config keys
    _HP_MAP = {
        "learning_rate":        "learning_rate",
        "weight_decay":         "weight_decay",
        "n_latent_recursions":  "n_latent_recursions",
        "n_improvement_cycles": "n_improvement_cycles",
        "n_supervision_steps":  "n_supervision_steps",
        "dropout":              "dropout",
        "adapter_dropout":      "adapter_dropout",
        "halt_loss_weight":     "halt_loss_weight",
        "num_experts":          "num_experts",
        "reduction_factor":     "reduction_factor",
        "completion_task_boost":"completion_task_boost",
        "warmup_ratio":         None,   # handled separately below
    }

    for hp_key, cfg_key in _HP_MAP.items():
        if hp_key in best_params and cfg_key is not None:
            overrides.append(f"{cfg_key}={best_params[hp_key]}")

    # Compute warmup_steps from warmup_ratio (approximate, based on dataset size)
    warmup_ratio = best_params.get("warmup_ratio", 0.1)
    # Approximate steps: ~22k training samples / batch_size=4 × num_epochs
    approx_total = int(22_000 / 4 * num_epochs)
    warmup_steps = max(100, int(approx_total * warmup_ratio))
    overrides.append(f"warmup_steps={warmup_steps}")

    # Fixed arch overrides
    overrides += [
        f"dim={arch['dim']}",
        f"n_heads={arch['n_heads']}",
        f"n_layers={arch['n_layers']}",
    ]

    cmd = [
        sys.executable, str(_ROOT / "train.py"),
        "task_name=NER+FPB+FiQA_SA+Headline+ConvFinQA",
    ] + overrides

    print("\n[Phase 3] Running command:")
    print("  " + " \\\n    ".join(cmd))

    result = subprocess.run(cmd, cwd=str(_ROOT))
    if result.returncode != 0:
        print(f"\n[Phase 3] ⚠ train.py exited with code {result.returncode}")
    else:
        print(f"\n[Phase 3 DONE] Checkpoint saved to {output_dir}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TRM Hyperparameter Optimisation Runner")
    p.add_argument("--phase", choices=["1", "2", "3", "all"], default="all",
                   help="Which phase(s) to run (default: all)")
    p.add_argument("--storage_dir", default=DEFAULT_STORAGE_DIR,
                   help="Directory for SQLite study files and best-param JSONs")
    p.add_argument("--cache_dir", default=DEFAULT_CACHE_DIR,
                   help="HuggingFace dataset cache directory")
    p.add_argument("--n_trials", type=int, default=None,
                   help="Override number of trials (applies to whichever phase is run)")
    p.add_argument("--subset", type=float, default=None,
                   help="Override data subset fraction (0–1)")
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--output_dir", default=None,
                   help="Output dir for Phase 3 checkpoint (default: storage_dir/best_checkpoint)")
    p.add_argument("--num_epochs_p3", type=int, default=20,
                   help="Number of epochs for Phase 3 full training")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[HPO] Device: {device}  |  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}  ({props.total_memory // 1024**2} MB)")

    os.makedirs(args.storage_dir, exist_ok=True)

    phases = ["1", "2", "3"] if args.phase == "all" else [args.phase]
    best1, best2 = None, None

    for phase in phases:
        if phase == "1":
            n   = args.n_trials or PHASE1_N_TRIALS
            sub = args.subset   or PHASE1_SUBSET
            best1 = run_phase1(
                storage_dir=args.storage_dir,
                cache_dir=args.cache_dir,
                n_trials=n, n_epochs=PHASE1_EPOCHS,
                subset=sub, batch_size=args.batch_size, device=device,
            )

        elif phase == "2":
            n   = args.n_trials or PHASE2_N_TRIALS
            sub = args.subset   or PHASE2_SUBSET
            best2 = run_phase2(
                storage_dir=args.storage_dir,
                cache_dir=args.cache_dir,
                best_phase1=best1,
                n_trials=n, n_epochs=PHASE2_EPOCHS,
                subset=sub, batch_size=args.batch_size, device=device,
            )

        elif phase == "3":
            out = args.output_dir or os.path.join(args.storage_dir, "best_checkpoint")
            run_phase3(
                storage_dir=args.storage_dir,
                best_params=best2,
                output_dir=out,
                num_epochs=args.num_epochs_p3,
            )

    print("\n[HPO] All phases complete.")


if __name__ == "__main__":
    main()
