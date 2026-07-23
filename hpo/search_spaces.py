"""
Search space definitions for TinyRecursiveModel HPO.

Two phases:
  Phase 1 — Broad Random Search: wide ranges to quickly discard bad regions.
  Phase 2 — Bayesian/TPE:        narrowed ranges centred on Phase-1 top configs.

Each `sample_*` function takes an Optuna `trial` and returns a flat dict of
hyperparameter values that the objective function passes to the model/trainer.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import optuna


# ── Phase 1: Broad random search ────────────────────────────────────────────

def sample_phase1(trial: optuna.Trial) -> Dict[str, Any]:
    """
    Broad search space for Phase 1 (RandomSampler).
    Covers all high-impact hyperparameters in wide ranges.
    Keeps architecture (dim/n_heads/n_layers) fixed to save compute.
    """
    return {
        # ── Optimiser ──────────────────────────────────────────────────────
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 0.1, log=True),
        # ── Recursion depth ────────────────────────────────────────────────
        "n_latent_recursions": trial.suggest_int("n_latent_recursions", 2, 8),
        "n_improvement_cycles": trial.suggest_int("n_improvement_cycles", 1, 5),
        "n_supervision_steps": trial.suggest_int("n_supervision_steps", 1, 5),
        # ── Regularisation ─────────────────────────────────────────────────
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        # ── Task sampling ──────────────────────────────────────────────────
        "completion_task_boost": trial.suggest_float("completion_task_boost", 1.0, 6.0),
    }


# ── Phase 2: Narrowed Bayesian search ───────────────────────────────────────

def sample_phase2(
    trial: optuna.Trial,
    best_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Narrowed search space for Phase 2 (TPESampler).

    If `best_params` is provided (top-1 config from Phase 1), numeric ranges
    are tightened to ±1 order-of-magnitude / ±2 integers around that point.
    Additional params not in Phase 1 are added here (MoA architecture, halt
    loss weight, warmup ratio, adapter dropout).

    Args:
        trial:       Optuna trial object.
        best_params: Best hyperparameter dict from Phase 1 (optional).
    """

    def _clamp(val, lo, hi):
        return max(lo, min(hi, val))

    # ── Derive ranges from Phase 1 best (if available) ────────────────────
    if best_params:
        best_lr  = best_params.get("learning_rate", 1.5e-4)
        lr_lo    = _clamp(best_lr / 10, 1e-5, 1e-3)
        lr_hi    = _clamp(best_lr * 10, 1e-4, 5e-3)

        best_wd  = best_params.get("weight_decay", 0.01)
        wd_lo    = _clamp(best_wd / 5, 1e-4, 5e-2)
        wd_hi    = _clamp(best_wd * 5, 1e-3, 0.1)

        best_nlr = best_params.get("n_latent_recursions", 3)
        nlr_lo   = _clamp(best_nlr - 2, 1, 8)
        nlr_hi   = _clamp(best_nlr + 2, 2, 10)

        best_nic = best_params.get("n_improvement_cycles", 3)
        nic_lo   = _clamp(best_nic - 1, 1, 5)
        nic_hi   = _clamp(best_nic + 2, 2, 7)

        best_nss = best_params.get("n_supervision_steps", 3)
        nss_lo   = _clamp(best_nss - 1, 1, 5)
        nss_hi   = _clamp(best_nss + 2, 2, 7)
    else:
        lr_lo, lr_hi     = 1e-5, 5e-3
        wd_lo, wd_hi     = 1e-4, 0.1
        nlr_lo, nlr_hi   = 2, 8
        nic_lo, nic_hi   = 1, 5
        nss_lo, nss_hi   = 1, 5

    return {
        # ── Optimiser ──────────────────────────────────────────────────────
        "learning_rate":     trial.suggest_float("learning_rate", lr_lo, lr_hi, log=True),
        "weight_decay":      trial.suggest_float("weight_decay", wd_lo, wd_hi, log=True),
        # ── Recursion depth ────────────────────────────────────────────────
        "n_latent_recursions":  trial.suggest_int("n_latent_recursions", nlr_lo, nlr_hi),
        "n_improvement_cycles": trial.suggest_int("n_improvement_cycles", nic_lo, nic_hi),
        "n_supervision_steps":  trial.suggest_int("n_supervision_steps", nss_lo, nss_hi),
        # ── Regularisation ─────────────────────────────────────────────────
        "dropout":         trial.suggest_float("dropout", 0.0, 0.3),
        "adapter_dropout": trial.suggest_float("adapter_dropout", 0.0, 0.2),
        # ── Auxiliary loss ─────────────────────────────────────────────────
        "halt_loss_weight": trial.suggest_float("halt_loss_weight", 0.01, 0.5, log=True),
        # ── MoA architecture ───────────────────────────────────────────────
        "num_experts":      trial.suggest_categorical("num_experts", [2, 4, 8]),
        "reduction_factor": trial.suggest_categorical("reduction_factor", [2, 4, 8]),
        # ── LR schedule ────────────────────────────────────────────────────
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.05, 0.2),
        # ── Task sampling ──────────────────────────────────────────────────
        "completion_task_boost": trial.suggest_float("completion_task_boost", 1.0, 6.0),
    }


# ── Fixed architecture params (not tuned during HPO) ────────────────────────

def get_fixed_arch_params() -> Dict[str, Any]:
    """
    Architecture hyperparameters kept fixed across all HPO trials.
    Matches the v8 baseline so results are fairly comparable.

    `max_seq_len` is reduced from 1024 → 512 during HPO to halve VRAM and
    compute per trial; Phase 3 full training restores 1024.
    """
    return {
        "dim": 384,
        "n_heads": 6,
        "n_layers": 3,
        "mlp_ratio": 4,
        "max_seq_len": 512,    # reduced for HPO speed; Phase 3 uses 1024
        "vocab_size": 50_000,
        "use_task_adapter": True,
        "use_checkpoint": True,
        "tie_embeddings": False,
        "use_less_is_more": False,
    }
