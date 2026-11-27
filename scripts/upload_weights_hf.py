#!/usr/bin/env python3
"""Upload local v2.0-v2.3 LoRA checkpoints to one Hugging Face Hub repo (subfolders v2.0..v2.3)."""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

VERSION_DIRS = {
    "v2.0": REPO_ROOT / "checkpoints" / "final_lora_v20",
    "v2.1": REPO_ROOT / "checkpoints" / "final_lora_v21",
    "v2.2": REPO_ROOT / "checkpoints" / "final_lora_v22",
    "v2.3": REPO_ROOT / "checkpoints" / "final_lora_v23",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload SATB v2.0-v2.3 LoRA adapters to Hugging Face Hub")
    parser.add_argument("--repo_id", type=str, required=True, help="Target HF repo, e.g. username/satb-grpo-v2-lab")
    parser.add_argument("--private", action="store_true", help="Create as private repo")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    for version, local_dir in VERSION_DIRS.items():
        if not local_dir.exists():
            raise FileNotFoundError(f"Missing checkpoint directory: {local_dir}")
        print(f"Uploading {local_dir.name} -> {args.repo_id}/{version} ...")
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=args.repo_id,
            path_in_repo=version,
            repo_type="model",
            commit_message=f"Upload SATB {version} LoRA adapter",
        )

    card = f"""---
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
  - rlhf
  - grpo
  - music
  - satb
  - midi
---

# SATB Composer RLHF/GRPO Lab Checkpoints (`v2.0` - `v2.3`)

Four LoRA adapter checkpoints on `Qwen/Qwen2.5-1.5B-Instruct` illustrating the reward engineering progression in `RLHF_CH6_LAB_auto_midi_satb_composer`:

- `v2.0/`: Reward Cliff (parallel 5ths/8ves cliff)
- `v2.1/`: Smooth parallel decay + `~-same-pitch` reward hacking
- `v2.2/`: Anti-hack patch + 1:4.5 risk-aversion collapse
- `v2.3/`: Risk-symmetric mastery (`Beat Gold DP = 96.67%`, Canon `0.9299`)
"""
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Add model card",
    )
    print(f"\nDone! Students can set HF_REPO_ID = {args.repo_id!r} in the notebook.")


if __name__ == "__main__":
    main()
