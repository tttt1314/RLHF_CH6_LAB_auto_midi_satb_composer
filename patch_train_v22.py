#!/usr/bin/env python3
"""Fast ~12-15 min v2.2 continuation training (SFT refresh + 30-step GRPO polish) from v2.1 LoRA."""

import argparse
import json
import os
import subprocess
import sys

os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
os.environ.setdefault("UNSLOTH_DECODE_CUDA_GRAPHS", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import satb_v2_core as v2
from train_satb_v2_sft_grpo import (
    _filter_kwargs,
    evaluate_gold_dp_baseline,
    evaluate_satb_v2_model,
    print_v2_table,
)

CANON_KEY = "C"
CANON_CHORDS = ["C", "C", "C", "C", "G", "G", "G", "G7", "Am", "Am", "Em", "Em", "F", "C", "G7", "C"]
CANON_SOPRANO = [
    "G5", "E5-F5", "G5", "E5-F5",
    "G4-A4", "B4-C5", "D5-E5", "F5",
    "E5", "C5-D5", "E5-B4", "B4-A4",
    "A4-C5", "E5-D5", "D5-B4", "C5",
]
CANON_BPM = 96


def _render_wav(sf_path: str, mid_path: str, wav_path: str):
    if not sf_path or not os.path.exists(sf_path):
        return
    res = subprocess.run(
        ["fluidsynth", "-ni", "-q", "-F", wav_path, "-r", "44100", sf_path, mid_path],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(f"Warning: fluidsynth failed on {mid_path}: {res.stderr}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="SATB v2.2 fast patch continuation trainer")
    parser.add_argument("--init_lora", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./satb_v22_results")
    parser.add_argument("--sft_epochs", type=int, default=2)
    parser.add_argument("--grpo_steps", type=int, default=30)
    parser.add_argument("--num_sft", type=int, default=240)
    parser.add_argument("--num_grpo", type=int, default=300)
    parser.add_argument("--orn_ratio", type=float, default=0.60)
    parser.add_argument("--soundfont", type=str, default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    args = parser.parse_args()

    from unsloth import FastLanguageModel
    from datasets import Dataset
    import inspect
    import torch
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "sft_checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "grpo_checkpoints"), exist_ok=True)
    canon_dir = os.path.join(args.output_dir, "canon_samples")
    os.makedirs(canon_dir, exist_ok=True)
    final_dir = os.path.join(args.output_dir, "final_lora_v22")
    os.makedirs(final_dir, exist_ok=True)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Resuming LoRA from {args.init_lora} (dtype={compute_dtype})", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.init_lora,
        max_seq_length=1024,
        dtype=compute_dtype,
        load_in_4bit=True,
        fast_inference=False,
        max_lora_rank=32,
        gpu_memory_utilization=0.5,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    FastLanguageModel.for_training(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable == 0:
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable > 0, "No trainable LoRA parameters found after loading init_lora!"
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total_params:,} ({100.0 * trainable / total_params:.2f}%)", flush=True)

    # Disjoint v2.2 dataset splits (includes new 4-beat sustained progressions)
    print(
        f"Building v2.2 splits (num_sft={args.num_sft}, num_grpo={args.num_grpo}, "
        f"num_eval=30, orn_ratio={args.orn_ratio})...",
        flush=True,
    )
    sft_rows, grpo_rows, eval_rows = v2.build_satb_v2_splits(
        num_sft=args.num_sft,
        num_grpo=args.num_grpo,
        num_eval=30,
        orn_ratio=args.orn_ratio,
        seed=2026,
    )
    gold_summary = evaluate_gold_dp_baseline(eval_rows)

    print("\n=== Stage 0: Initial v2.1 LoRA on v2.2 Eval Set ===", flush=True)
    init_eval = evaluate_satb_v2_model(model, tokenizer, eval_rows, batch_size=6)
    with open(os.path.join(args.output_dir, "init_v21_on_v22_eval.json"), "w", encoding="utf-8") as f:
        json.dump(init_eval, f, ensure_ascii=False, indent=2)
    print("Init Summary:", json.dumps(init_eval["summary"], indent=2), flush=True)

    # Stage 1: SFT Refresh
    print(f"\n=== Stage 1: v2.2 SFT Refresh ({args.num_sft} pieces x {args.sft_epochs} epochs) ===", flush=True)
    sft_ds = Dataset.from_list(
        [
            {"text": tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)}
            for r in sft_rows
        ]
    )
    FastLanguageModel.for_training(model)
    sft_kwargs = {
        "output_dir": os.path.join(args.output_dir, "sft_checkpoints"),
        "num_train_epochs": args.sft_epochs,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 8e-5,
        "warmup_steps": 5,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "logging_steps": 5,
        "save_strategy": "no",
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "dataset_text_field": "text",
        "max_length": 1024,
        "max_seq_length": 1024,
        "packing": False,
        "report_to": "none",
        "seed": 2026,
    }
    sft_args = SFTConfig(**_filter_kwargs(SFTConfig, sft_kwargs))
    st_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    sft_trainer_kwargs = {
        "model": model,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "train_dataset": sft_ds,
        "args": sft_args,
    }
    if "processing_class" in st_params:
        sft_trainer_kwargs.pop("tokenizer", None)
    else:
        sft_trainer_kwargs.pop("processing_class", None)
    SFTTrainer(**{k: v for k, v in sft_trainer_kwargs.items() if k in st_params}).train()

    post_sft_eval = evaluate_satb_v2_model(model, tokenizer, eval_rows, batch_size=6)
    with open(os.path.join(args.output_dir, "post_sft_v22_eval.json"), "w", encoding="utf-8") as f:
        json.dump(post_sft_eval, f, ensure_ascii=False, indent=2)
    print_v2_table(init_eval["summary"], post_sft_eval["summary"], None, gold_summary)

    # Stage 2: Short GRPO Polish
    print(f"\n=== Stage 2: v2.2 GRPO Polish ({args.grpo_steps} steps) ===", flush=True)
    grpo_ds = Dataset.from_list(grpo_rows)
    FastLanguageModel.for_training(model)
    grpo_kwargs = {
        "output_dir": os.path.join(args.output_dir, "grpo_checkpoints"),
        "learning_rate": 1.0e-5,
        "warmup_steps": max(1, int(0.1 * args.grpo_steps)),
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "logging_steps": 5,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "num_generations": 4,
        "max_completion_length": 320,
        "max_steps": args.grpo_steps,
        "save_steps": args.grpo_steps,
        "save_total_limit": 1,
        "beta": 0.04,
        "temperature": 0.85,
        "max_grad_norm": 1.0,
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "report_to": "none",
        "seed": 2026,
    }
    grpo_args = GRPOConfig(**_filter_kwargs(GRPOConfig, grpo_kwargs))
    grpo_trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=v2.SATB_V2_REWARD_FUNCS,
        args=grpo_args,
        train_dataset=grpo_ds,
    )
    grpo_trainer.train()

    with open(os.path.join(args.output_dir, "grpo_training_log_v22.json"), "w", encoding="utf-8") as f:
        json.dump(grpo_trainer.state.log_history, f, ensure_ascii=False, indent=2)

    post_grpo_eval = evaluate_satb_v2_model(model, tokenizer, eval_rows, batch_size=6)
    with open(os.path.join(args.output_dir, "post_grpo_v22_eval.json"), "w", encoding="utf-8") as f:
        json.dump(post_grpo_eval, f, ensure_ascii=False, indent=2)

    print_v2_table(init_eval["summary"], post_sft_eval["summary"], post_grpo_eval["summary"], gold_summary)

    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("Saved v2.2 LoRA to:", final_dir, flush=True)

    # Immediate Unseen Canon Climax Inference (Greedy + Best-of-4)
    print("\n=== Unseen Canon Climax Inference (v2.2) ===", flush=True)
    FastLanguageModel.for_inference(model)
    canon_row = v2.make_satb_v2_prompt_row(CANON_KEY, CANON_CHORDS, CANON_SOPRANO)
    prompt_text = tokenizer.apply_chat_template(canon_row["prompt"], tokenize=False, add_generation_prompt=True)

    def _gen(do_sample: bool, seed: int = 42) -> str:
        if do_sample:
            torch.manual_seed(seed)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        kw = {
            "max_new_tokens": 320,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            kw.update({"temperature": 0.7, "top_p": 0.9})
        with torch.no_grad():
            out = model.generate(**inputs, **kw)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    greedy_raw = _gen(do_sample=False)
    ev_greedy = v2.evaluate_satb_v2(greedy_raw, CANON_KEY, CANON_CHORDS, CANON_SOPRANO)
    parsed_greedy, _ = v2.extract_satb_v2(greedy_raw, expected_beats=len(CANON_CHORDS))
    print(f"Canon Greedy: format_ok={ev_greedy['format_ok']}, score={ev_greedy['total_score']:.4f}, p_viol={ev_greedy['parallel_violations']}, reattack={ev_greedy['static_reattack_beats']}, ties={ev_greedy['tie_count']}, orn={ev_greedy['valid_ornaments']}", flush=True)
    print(greedy_raw, flush=True)

    if parsed_greedy is not None:
        mid_g = os.path.join(canon_dir, "canon_v22_grpo.mid")
        abc_g = os.path.join(canon_dir, "canon_v22_grpo.abc")
        wav_g = os.path.join(canon_dir, "canon_v22_grpo.wav")
        v2.write_satb_v2_midi(mid_g, CANON_SOPRANO, *parsed_greedy, bpm=CANON_BPM)
        with open(abc_g, "w", encoding="utf-8") as f:
            f.write(v2.satb_v2_to_abc(CANON_KEY, CANON_CHORDS, CANON_SOPRANO, *parsed_greedy, title="Canon Climax - v2.2 GRPO"))
        _render_wav(args.soundfont, mid_g, wav_g)

    best_sample = None
    for sd in (1, 2, 3, 4):
        s_raw = _gen(do_sample=True, seed=sd)
        s_ev = v2.evaluate_satb_v2(s_raw, CANON_KEY, CANON_CHORDS, CANON_SOPRANO)
        s_parsed, _ = v2.extract_satb_v2(s_raw, expected_beats=len(CANON_CHORDS))
        print(f"Canon Sample seed={sd}: format_ok={s_ev['format_ok']}, score={s_ev['total_score']:.4f}, p_viol={s_ev['parallel_violations']}, ties={s_ev['tie_count']}, orn={s_ev['valid_ornaments']}", flush=True)
        if s_parsed is not None and (best_sample is None or s_ev["total_score"] > best_sample["eval"]["total_score"]):
            best_sample = {"seed": sd, "raw": s_raw, "eval": s_ev, "parsed": s_parsed}

    exported_best4 = False
    if best_sample is not None:
        if parsed_greedy is None or best_sample["eval"]["total_score"] > ev_greedy["total_score"] + 0.01:
            stem = "canon_v22_grpo" if parsed_greedy is None else "canon_v22_grpo_best4"
            mid_b = os.path.join(canon_dir, f"{stem}.mid")
            abc_b = os.path.join(canon_dir, f"{stem}.abc")
            wav_b = os.path.join(canon_dir, f"{stem}.wav")
            v2.write_satb_v2_midi(mid_b, CANON_SOPRANO, *best_sample["parsed"], bpm=CANON_BPM)
            with open(abc_b, "w", encoding="utf-8") as f:
                f.write(v2.satb_v2_to_abc(CANON_KEY, CANON_CHORDS, CANON_SOPRANO, *best_sample["parsed"], title=f"Canon Climax - v2.2 GRPO (seed={best_sample['seed']})"))
            _render_wav(args.soundfont, mid_b, wav_b)
            exported_best4 = stem == "canon_v22_grpo_best4"
            print(f"\n=== Canon Best-of-4 Sampled (seed={best_sample['seed']}) ===", flush=True)
            print(best_sample["raw"], flush=True)

    canon_payload = {
        "key": CANON_KEY,
        "chords": CANON_CHORDS,
        "soprano": CANON_SOPRANO,
        "bpm": CANON_BPM,
        "greedy": {"raw": greedy_raw, "eval": ev_greedy},
        "best_sample": {
            "seed": best_sample["seed"],
            "raw": best_sample["raw"],
            "eval": best_sample["eval"],
        }
        if best_sample
        else None,
        "exported_best4": exported_best4,
    }
    with open(os.path.join(args.output_dir, "canon_v22_results.json"), "w", encoding="utf-8") as f:
        json.dump(canon_payload, f, ensure_ascii=False, indent=2)
    print("Done v2.2 patch training & Canon inference!", flush=True)


if __name__ == "__main__":
    main()
