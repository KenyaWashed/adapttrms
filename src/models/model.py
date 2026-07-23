from transformers import AutoModelForCausalLM
import torch
import torch.nn as nn
import os


def get_model(**kwargs):
    """Load HuggingFace pretrained model."""
    # Remove custom-only kwargs that are not valid for HF from_pretrained
    custom_only = {
        "vocab_size",
        "max_seq_len",
        "dim",
        "n_heads",
        "n_layers",
        "mlp_ratio",
        "n_latent_recursions",
        "n_improvement_cycles",
        "checkpoint_path",
    }
    kwargs = {k: v for k, v in kwargs.items() if k not in custom_only}
    if kwargs.pop("model_parallel", False):
        model = AutoModelForCausalLM.from_pretrained(device_map="auto", **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(**kwargs)
    return model


def get_custom_model(model_type, checkpoint_path=None, **kwargs):
    """
    Load custom model classes.

    Args:
        model_type (str): Type of custom model to load.
            Currently supports: "tiny_recursive"
        checkpoint_path (str | None): Path to a trained .pt checkpoint.
            If provided, loads model_state_dict from the checkpoint so the
            model starts from trained weights instead of random initialisation.
            Pass None or the string "null" to skip checkpoint loading.
        **kwargs: Model-specific architecture parameters.

    Returns:
        Instantiated model (optionally with trained weights loaded).
    """
    if model_type == "tiny_recursive":
        from .tiny_recursive_model import TinyRecursiveModel

        supported_kwargs = {
            "vocab_size",
            "dim",
            "n_heads",
            "n_layers",
            "mlp_ratio",
            "max_seq_len",
            "n_latent_recursions",
            "n_improvement_cycles",
            "dropout",
            "use_checkpoint",
            "tie_embeddings",
            "adapter_dropout",
            "use_task_adapter",
            "use_less_is_more",
            "num_experts",        # HPO-tunable: MoA number of experts
            "reduction_factor",   # HPO-tunable: MoA bottleneck ratio
            "halt_loss_weight",   # HPO-tunable: halting loss coefficient
        }
        clean_kwargs = {k: v for k, v in kwargs.items() if k in supported_kwargs}
        # Default vocab_size=50000 matches the inference command (vocab_size=50000)
        clean_kwargs.setdefault("vocab_size", kwargs.get("vocab_size", 50000))
        model = TinyRecursiveModel(**clean_kwargs)

        # ── Load trained checkpoint ──────────────────────────────────────────
        if checkpoint_path is not None and str(checkpoint_path) not in ("null", "None", ""):
            if os.path.isfile(str(checkpoint_path)):
                print(f"[model.py] Loading checkpoint: {checkpoint_path}")
                ckpt = torch.load(str(checkpoint_path), map_location="cpu")
                # Support both raw state_dict and wrapped checkpoint dicts
                state_dict = ckpt.get("model_state_dict", ckpt)
                missing, unexpected = model.load_state_dict(state_dict, strict=False)
                if missing:
                    n = len(missing)
                    print(f"[model.py] Missing keys ({n}): {missing[:5]}{'...' if n > 5 else ''}")
                if unexpected:
                    n = len(unexpected)
                    print(f"[model.py] Unexpected keys ({n}): {unexpected[:5]}{'...' if n > 5 else ''}")
                print("[model.py] Checkpoint loaded successfully.")
            else:
                print(
                    f"[model.py] WARNING: checkpoint_path='{checkpoint_path}' does not exist. "
                    "Model will use random weights — predictions will be meaningless."
                )

        return model
    else:
        raise ValueError(f"Unknown custom model type: {model_type}")


def _infer_max_seq_len_from_checkpoint(checkpoint_path: str) -> int | None:
    """
    Peek at the checkpoint to determine the max_seq_len it was trained with.
    We read the shape of `pos_emb.weight` (shape = [max_seq_len, dim]).
    Returns None if the key is not found or the file cannot be read.
    """
    try:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt)
        if "pos_emb.weight" in state_dict:
            seq_len = state_dict["pos_emb.weight"].shape[0]
            print(f"[model.py] Detected checkpoint max_seq_len={seq_len} from pos_emb.weight")
            return seq_len
    except Exception as e:
        print(f"[model.py] Could not peek at checkpoint for max_seq_len: {e}")
    return None


def get_model_by_name(model_name, model_type="huggingface", checkpoint_path=None, **kwargs):
    """
    Unified interface to load models by name.

    Args:
        model_name (str): HuggingFace model identifier OR custom model type
            (e.g. "tiny_recursive").
        model_type (str): "huggingface" or "custom".
        checkpoint_path (str | None): Path to a trained checkpoint (.pt).
            Only used when model_type="custom".
        **kwargs: Additional model/tokenizer parameters.
            For custom models, if `max_seq_len` differs from what the checkpoint
            was trained with, the checkpoint's value takes priority to avoid a
            size-mismatch error.

    Returns:
        Instantiated model.
    """
    if model_type == "huggingface":
        return get_model(pretrained_model_name_or_path=model_name, **kwargs)
    elif model_type == "custom":
        # ── Auto-align max_seq_len with checkpoint ──────────────────────────
        if checkpoint_path is not None and str(checkpoint_path) not in ("null", "None", ""):
            if os.path.isfile(str(checkpoint_path)):
                ckpt_seq_len = _infer_max_seq_len_from_checkpoint(checkpoint_path)
                if ckpt_seq_len is not None:
                    requested = kwargs.get("max_seq_len")
                    if requested is not None and int(requested) != ckpt_seq_len:
                        print(
                            f"[model.py] WARNING: requested max_seq_len={requested} differs from "
                            f"checkpoint max_seq_len={ckpt_seq_len}. "
                            f"Building model with max_seq_len={ckpt_seq_len} to avoid size mismatch."
                        )
                    kwargs["max_seq_len"] = ckpt_seq_len
        return get_custom_model(model_name, checkpoint_path=checkpoint_path, **kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
