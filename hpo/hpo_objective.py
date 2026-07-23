"""
Optuna objective function for TinyRecursiveModel HPO.

Each trial:
  1. Samples a hyperparameter configuration from `search_space_fn`.
  2. Builds train / validation splits (per-task, stratified).
  3. Trains a fresh model for `n_train_epochs` on a data subset.
  4. Evaluates a weighted composite validation loss across all five tasks.
  5. Reports intermediate values per epoch so Optuna's MedianPruner can
     abort unpromising trials early.
  6. Frees VRAM between trials (gc + cuda.empty_cache).

Usage (indirect — called from hpo_run.py):
    objective = build_objective(arch_params, sample_phase1, n_train_epochs=2, ...)
    study.optimize(objective, n_trials=25)
"""
from __future__ import annotations

import gc
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import optuna
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    Subset,
    WeightedRandomSampler,
    random_split,
)

from src.dataset_readers.train_dsr import TrainDatasetReader, collate_fn
from src.models.model import get_custom_model


# ── Task configuration ───────────────────────────────────────────────────────

ALL_TASKS: List[str] = ["NER", "FPB", "FiQA_SA", "Headline", "ConvFinQA"]

# Completion tasks are harder → given higher weight in composite val loss.
TASK_VAL_WEIGHTS: Dict[str, float] = {
    "NER":       0.25,
    "ConvFinQA": 0.30,
    "FPB":       0.15,
    "FiQA_SA":   0.15,
    "Headline":  0.15,
}

# Tasks that use a text-completion objective (class_num == 1)
COMPLETION_TASKS = {"NER", "ConvFinQA"}


# ── Dataset helpers ──────────────────────────────────────────────────────────

def _build_dataset_splits(
    tokenizer_name: str = "gpt2",
    max_length: int = 512,
    generate_max_len: int = 64,
    cache_dir: str = "/kaggle/working/cache",
    val_fraction: float = 0.2,
    subset_fraction: float = 1.0,
    task_names: Optional[List[str]] = None,
    seed: int = 42,
) -> Tuple[Dict[str, Dataset], Dict[str, Dataset]]:
    """
    Load all tasks and return per-task train / val subsets.

    Parameters
    ----------
    tokenizer_name:   HF tokeniser identifier.
    max_length:       Maximum tokenised sequence length (prompt + answer).
    generate_max_len: Tokens reserved for answer portion.
    cache_dir:        Directory for HuggingFace dataset cache.
    val_fraction:     Fraction of each task's data held out for validation.
    subset_fraction:  Fraction of each task's data used in total (for HPO speed).
    task_names:       Tasks to load; defaults to ALL_TASKS.
    seed:             Random seed for reproducibility.

    Returns
    -------
    train_sets : dict[task_name → Dataset]
    val_sets   : dict[task_name → Dataset]
    """
    if task_names is None:
        task_names = ALL_TASKS

    train_sets: Dict[str, Dataset] = {}
    val_sets:   Dict[str, Dataset] = {}
    rng = torch.Generator().manual_seed(seed)

    for task_name in task_names:
        try:
            ds = TrainDatasetReader(
                model_name="tiny_recursive",
                task_name=task_name,
                split="train",
                max_length=max_length,
                generate_max_len=generate_max_len,
                cache_dir=cache_dir,
                add_bos_token=False,
                tokenizer_name=tokenizer_name,
            )
        except Exception as exc:
            print(f"[HPO] Skipping {task_name}: {exc}")
            continue

        n = len(ds)
        # Optional random subset
        if subset_fraction < 1.0:
            n_sub = max(8, int(n * subset_fraction))
            idx = torch.randperm(n, generator=rng)[:n_sub].tolist()
            ds = Subset(ds, idx)
            n = n_sub

        # Train / val split
        n_val   = max(2, int(n * val_fraction))
        n_train = max(1, n - n_val)
        train_ds, val_ds = random_split(ds, [n_train, n_val], generator=rng)

        train_sets[task_name] = train_ds
        val_sets[task_name]   = val_ds

    return train_sets, val_sets


def _build_train_loader(
    train_sets: Dict[str, Dataset],
    completion_task_boost: float,
    pad_token_id: int,
    batch_size: int,
) -> DataLoader:
    """
    Concatenate per-task datasets into a single DataLoader with inverse-
    frequency + completion-task weighting (mirrors train.py WeightedSampler).
    """
    all_datasets: List[Dataset] = []
    all_weights:  List[float]   = []

    total = sum(len(ds) for ds in train_sets.values())
    for task_name, ds in train_sets.items():
        n = len(ds)
        w = total / max(1, n)                         # inverse-frequency
        if task_name in COMPLETION_TASKS:
            w *= completion_task_boost                # extra boost
        all_datasets.append(ds)
        all_weights.extend([w] * n)

    combined = ConcatDataset(all_datasets)
    sampler  = WeightedRandomSampler(
        weights=all_weights, num_samples=len(all_weights), replacement=True
    )
    return DataLoader(
        combined,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=lambda b: collate_fn(b, pad_token_id=pad_token_id),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# ── Validation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def _compute_val_loss(
    model:        torch.nn.Module,
    val_sets:     Dict[str, Dataset],
    pad_token_id: int,
    device:       torch.device,
    vocab_size:   int,
    batch_size:   int = 4,
) -> float:
    """
    Compute a weighted composite validation loss across all tasks.

    Uses n_supervision_steps=1 to keep evaluation fast.
    Returns float('inf') if no valid batches were found.
    """
    model.eval()
    weighted_loss = 0.0
    total_weight  = 0.0

    for task_name, val_ds in val_sets.items():
        if len(val_ds) == 0:
            continue

        loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, pad_token_id=pad_token_id),
            num_workers=0,
        )

        task_loss = 0.0
        n_batches = 0

        for batch in loader:
            input_ids   = batch["input_ids"].to(device)
            labels      = batch["labels"].to(device)
            attn        = batch["attention_mask"].to(device)
            task_type_id = batch.get("task_type_id", 0)
            if isinstance(task_type_id, torch.Tensor):
                task_type_id = int(task_type_id.item())

            lbl = labels.clone()
            mask = lbl != -100
            lbl[mask] = lbl[mask].clamp(0, vocab_size - 1)

            loss = model(
                input_ids=input_ids,
                attention_mask=attn,
                targets=lbl,
                n_supervision_steps=1,   # fast eval: single supervision step
                task_type_id=task_type_id,
            )

            if torch.isfinite(loss):
                task_loss += loss.item()
                n_batches += 1

        if n_batches > 0:
            w = TASK_VAL_WEIGHTS.get(task_name, 0.2)
            weighted_loss += w * (task_loss / n_batches)
            total_weight  += w

    model.train()
    return weighted_loss / total_weight if total_weight > 0 else float("inf")


# ── Objective factory ────────────────────────────────────────────────────────

def build_objective(
    arch_params:      Dict[str, Any],
    search_space_fn:  Callable,
    n_train_epochs:   int   = 2,
    subset_fraction:  float = 0.2,
    cache_dir:        str   = "/kaggle/working/cache",
    max_length:       int   = 512,
    generate_max_len: int   = 64,
    batch_size:       int   = 8,
    grad_clip:        float = 1.0,
    device:           Optional[torch.device] = None,
    phase_label:      str   = "P1",
) -> Callable[[optuna.Trial], float]:
    """
    Factory that returns an Optuna objective closure bound to the given config.

    Parameters
    ----------
    arch_params:      Fixed model architecture dict (dim, n_heads, …).
    search_space_fn:  Function (trial, **kw) → dict of sampled HPs.
                      Use `sample_phase1` or `partial(sample_phase2, best_params=…)`.
    n_train_epochs:   Number of epochs per trial (2 for Phase 1, 3 for Phase 2).
    subset_fraction:  Fraction of each task's training data used per trial.
    cache_dir:        HuggingFace dataset cache directory.
    max_length:       Tokeniser max length (reduced to 512 for HPO).
    generate_max_len: Tokens reserved for answer generation.
    batch_size:       Batch size for training and validation.
    grad_clip:        Gradient norm clipping value.
    device:           Torch device (auto-detected if None).
    phase_label:      Label printed in logs ("P1" / "P2").
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_size    = arch_params.get("vocab_size", 50_000)
    tokenizer_name = "gpt2"

    # Resolve pad token once
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=cache_dir)
    pad_token_id = _tok.pad_token_id or _tok.eos_token_id or 0

    def objective(trial: optuna.Trial) -> float:
        # ── 1. Sample hyperparameters ────────────────────────────────────
        hp = search_space_fn(trial)

        lr             = hp["learning_rate"]
        n_latent       = hp["n_latent_recursions"]
        n_cycles       = hp["n_improvement_cycles"]
        n_supervision  = hp["n_supervision_steps"]
        dropout        = hp["dropout"]
        adapter_dropout= hp.get("adapter_dropout", 0.0)
        wd             = hp.get("weight_decay", 0.01)
        halt_w         = hp.get("halt_loss_weight", 0.1)
        boost          = hp.get("completion_task_boost", 3.0)
        num_experts    = int(hp.get("num_experts", 4))
        red_factor     = int(hp.get("reduction_factor", 4))
        warmup_ratio   = hp.get("warmup_ratio", 0.1)

        print(
            f"\n[{phase_label} | Trial {trial.number}] "
            f"lr={lr:.2e}  n_lat={n_latent}  n_cyc={n_cycles}  n_sup={n_supervision}  "
            f"drop={dropout:.2f}  experts={num_experts}  rf={red_factor}  boost={boost:.1f}"
        )

        try:
            # ── 2. Datasets ──────────────────────────────────────────────
            train_sets, val_sets = _build_dataset_splits(
                tokenizer_name=tokenizer_name,
                max_length=max_length,
                generate_max_len=generate_max_len,
                cache_dir=cache_dir,
                subset_fraction=subset_fraction,
            )
            if not train_sets:
                raise optuna.exceptions.TrialPruned("No datasets loaded.")

            train_loader = _build_train_loader(
                train_sets, boost, pad_token_id, batch_size
            )

            # ── 3. Model ─────────────────────────────────────────────────
            model_kwargs = {
                **arch_params,
                "n_latent_recursions":  n_latent,
                "n_improvement_cycles": n_cycles,
                "dropout":              dropout,
                "adapter_dropout":      adapter_dropout,
                "num_experts":          num_experts,
                "reduction_factor":     red_factor,
                "halt_loss_weight":     halt_w,
                "max_seq_len":          max_length,
            }
            model = get_custom_model(model_type="tiny_recursive", **model_kwargs).to(device)

            # ── 4. Optimiser & LR scheduler ──────────────────────────────
            optimizer    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            total_steps  = n_train_epochs * len(train_loader)
            warmup_steps = max(10, int(total_steps * warmup_ratio))

            def _lr_lambda(step: int) -> float:
                if step < warmup_steps:
                    return step / max(1, warmup_steps)
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

            scheduler = LambdaLR(optimizer, _lr_lambda)
            # Use updated AMP API (torch.cuda.amp.GradScaler deprecated in PyTorch 2.x)
            _use_amp = torch.cuda.is_available()
            scaler   = torch.amp.GradScaler('cuda', enabled=_use_amp)

            # ── 5. Training loop ─────────────────────────────────────────
            model.train()
            for epoch in range(n_train_epochs):
                epoch_loss = 0.0
                n_batches  = 0

                for batch in train_loader:
                    input_ids    = batch["input_ids"].to(device)
                    labels       = batch["labels"].to(device)
                    attn         = batch["attention_mask"].to(device)
                    task_type_id = batch.get("task_type_id", 0)
                    if isinstance(task_type_id, torch.Tensor):
                        task_type_id = int(task_type_id.item())

                    lbl  = labels.clone()
                    mask = lbl != -100
                    lbl[mask] = lbl[mask].clamp(0, vocab_size - 1)

                    optimizer.zero_grad(set_to_none=True)
                    # Use updated AMP API (torch.cuda.amp.autocast deprecated in PyTorch 2.x)
                    with torch.amp.autocast('cuda', enabled=_use_amp):
                        loss = model(
                            input_ids=input_ids,
                            attention_mask=attn,
                            targets=lbl,
                            n_supervision_steps=n_supervision,
                            task_type_id=task_type_id,
                        )

                    if not torch.isfinite(loss):
                        continue

                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                    # Track scale to detect scaler overflow-skip.
                    # When gradients are inf/nan, scaler skips optimizer.step();
                    # calling scheduler.step() in that case triggers a PyTorch warning.
                    _scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    # Only advance scheduler when optimizer actually stepped
                    # (i.e., scaler did NOT reduce scale due to overflow).
                    if scaler.get_scale() >= _scale_before:
                        scheduler.step()

                    epoch_loss += loss.item()
                    n_batches  += 1

                # ── Intermediate report for pruning ──────────────────────
                val_loss   = _compute_val_loss(
                    model, val_sets, pad_token_id, device, vocab_size, batch_size
                )
                train_avg  = epoch_loss / max(1, n_batches)
                print(
                    f"  [Trial {trial.number}] Epoch {epoch+1}/{n_train_epochs} "
                    f"train={train_avg:.4f}  val={val_loss:.4f}"
                )

                trial.report(val_loss, epoch)
                if trial.should_prune():
                    print(f"  [Trial {trial.number}] ✂ Pruned at epoch {epoch+1}.")
                    raise optuna.exceptions.TrialPruned()

            # ── 6. Final validation loss ──────────────────────────────────
            final_val = _compute_val_loss(
                model, val_sets, pad_token_id, device, vocab_size, batch_size
            )
            print(f"[{phase_label} | Trial {trial.number}] ✓ val_loss={final_val:.4f}")
            return final_val

        except optuna.exceptions.TrialPruned:
            raise
        except Exception as exc:
            print(f"[Trial {trial.number}] ERROR: {exc}")
            raise optuna.exceptions.TrialPruned(f"Exception: {exc}")
        finally:
            # Always free VRAM between trials
            try:
                del model
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return objective
