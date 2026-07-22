"""
Push a trained TinyRecursiveModel checkpoint to Hugging Face Hub.

Usage:
    python push_to_hub.py \
        --checkpoint ./checkpoints/v7_all_tasks/best_ep5_step1000.pt \
        --repo-id your-username/adapttrms-tiny-recursive \
        --token hf_xxxxxxxxxxxx \
        [--private]

The script will:
1. Create the repo on HF Hub if it does not exist yet.
2. Upload the .pt checkpoint file as the model weights.
3. Upload tiny_recursive_model.py and model.py as source code.
4. Generate and upload a README / model card.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import torch


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Push TinyRecursiveModel weights to Hugging Face Hub")
    p.add_argument("--checkpoint",  required=True,  help="Path to the .pt checkpoint file")
    p.add_argument("--repo-id",     required=True,  help="HF repo id, e.g. username/my-model")
    p.add_argument("--token",       default=None,   help="HF token (or set HF_TOKEN env var)")
    p.add_argument("--private",     action="store_true", help="Create as private repository")
    p.add_argument("--config-file", default=None,
                   help="Path to a JSON/YAML config file to upload alongside the weights")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def resolve_token(token):
    tok = token or os.environ.get("HF_TOKEN", "")
    if not tok:
        print(
            "[ERROR] No HF token found.  Pass --token hf_xxx  or  "
            "set the HF_TOKEN environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)
    return tok


def extract_model_config(ckpt_path):
    """Read config metadata stored inside the checkpoint (if any)."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg   = ckpt.get("config", {})
    epoch = ckpt.get("epoch", "?")
    step  = ckpt.get("step",  "?")
    return cfg, epoch, step


def build_model_card(repo_id, cfg, epoch, step, ckpt_filename):
    model_name = repo_id.split("/")[-1]
    rows = "\n".join(f"| {k} | {v} |" for k, v in cfg.items())
    return f"""---
license: mit
tags:
  - finance
  - NER
  - sentiment-analysis
  - question-answering
  - tiny-recursive-model
  - adapttrms
---

# {model_name}

A **TinyRecursiveModel** (TRM) checkpoint trained on financial NLP tasks via the
[AdaptTRMS](https://github.com/your-username/adapttrms) framework.

## Training details

| Key | Value |
|-----|-------|
| Checkpoint file | `{ckpt_filename}` |
| Epoch | {epoch} |
| Step  | {step}  |
{rows}

## How to use

```python
import torch
from src.models.model import get_custom_model

model = get_custom_model(
    model_type="tiny_recursive",
    checkpoint_path="<path-to-downloaded-checkpoint>",
    vocab_size={cfg.get("vocab_size", 50000)},
    dim={cfg.get("dim", 384)},
    n_heads={cfg.get("n_heads", 6)},
    n_layers={cfg.get("n_layers", 3)},
    n_latent_recursions={cfg.get("n_latent_recursions", 3)},
    n_improvement_cycles={cfg.get("n_improvement_cycles", 3)},
)
```

## License

MIT
"""


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        print("[ERROR] huggingface_hub is not installed.  Run:  pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    token     = resolve_token(args.token)
    ckpt_path = Path(args.checkpoint)
    repo_id   = args.repo_id
    repo_type = "model"

    if not ckpt_path.is_file():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    api = HfApi(token=token)

    # ── 1. Create repo (no-op if already exists) ──────────────────────────
    print(f"[Hub] Creating / verifying repo: {repo_id}")
    create_repo(
        repo_id=repo_id,
        token=token,
        repo_type=repo_type,
        private=args.private,
        exist_ok=True,
    )
    print(f"[Hub] Repo ready: https://huggingface.co/{repo_id}")

    # ── 2. Upload checkpoint ───────────────────────────────────────────────
    print(f"[Hub] Uploading checkpoint: {ckpt_path.name}  (this may take a while ...)")
    api.upload_file(
        path_or_fileobj=str(ckpt_path),
        path_in_repo=ckpt_path.name,
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        commit_message=f"Add checkpoint: {ckpt_path.name}",
    )
    print("[Hub] Checkpoint uploaded.")

    # ── 3. Upload source files ─────────────────────────────────────────────
    src_root = Path(__file__).parent / "src" / "models"
    for fname in ("tiny_recursive_model.py", "model.py"):
        fpath = src_root / fname
        if fpath.is_file():
            print(f"[Hub] Uploading source: {fname}")
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=f"src/models/{fname}",
                repo_id=repo_id,
                repo_type=repo_type,
                token=token,
                commit_message=f"Add source: {fname}",
            )

    # ── 4. Upload optional config file ────────────────────────────────────
    if args.config_file:
        cfg_path = Path(args.config_file)
        if cfg_path.is_file():
            print(f"[Hub] Uploading config: {cfg_path.name}")
            api.upload_file(
                path_or_fileobj=str(cfg_path),
                path_in_repo=cfg_path.name,
                repo_id=repo_id,
                repo_type=repo_type,
                token=token,
                commit_message=f"Add config: {cfg_path.name}",
            )

    # ── 5. Generate and upload model card ─────────────────────────────────
    print("[Hub] Generating model card ...")
    cfg, epoch, step = extract_model_config(str(ckpt_path))
    card_text = build_model_card(repo_id, cfg, epoch, step, ckpt_path.name)

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
        tmp.write(card_text)
        tmp_path = tmp.name

    api.upload_file(
        path_or_fileobj=tmp_path,
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        commit_message="Add model card",
    )
    os.unlink(tmp_path)
    print("[Hub] Model card uploaded.")

    # ── Done ──────────────────────────────────────────────────────────────
    print(f"\nDone!  View your model at: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
