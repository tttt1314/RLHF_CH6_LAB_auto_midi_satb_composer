#!/usr/bin/env python3
"""Headless 3-stage (Base -> SFT Cold-Start -> GRPO) script for v2 Rhythmic SATB Accompaniment."""

import argparse
import inspect
import json
import os
import sys

os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
os.environ.setdefault("UNSLOTH_DECODE_CUDA_GRAPHS", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import satb_v2_core as v2


def _filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    valid = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    if "warmup_steps" in filtered and "warmup_ratio" in filtered:
        filtered.pop("warmup_ratio")
    if "max_length" in filtered and "max_seq_length" in filtered:
        filtered.pop("max_seq_length")
    return filtered


def _summarize_records(records: list[dict], gold_dp_scores: list[float] | None = None) -> dict:
    n = max(1, len(records))
    summary = {
        "n": len(records),
        "format_pct": 100.0 * sum(1 for r in records if r["format_ok"]) / n,
        "clean_format_pct": 100.0 * sum(1 for r in records if r["is_clean"]) / n,
        "on_beat_legality_pct": 100.0 * sum(r["on_beat_legality_rate"] for r in records) / n,
        "bass_match_pct": 100.0 * sum(r["bass_match_rate"] for r in records) / n,
        "completeness_pct": 100.0 * sum(r["completeness_rate"] for r in records) / n,
        "no_crossing_pct": 100.0 * sum(r["no_crossing_rate"] for r in records) / n,
        "zero_parallel_pieces_pct": 100.0 * sum(1 for r in records if r["format_ok"] and r["parallel_violations"] == 0) / n,
        "mean_parallel_violations": sum(r["parallel_violations"] for r in records) / n,
        "mean_illegal_offbeats": sum(r["illegal_offbeats"] for r in records) / n,
        "inner_mobility_pct": 100.0 * sum(r["mobility_rate"] for r in records) / n,
        "mean_static_reattacks": sum(r["static_reattack_beats"] for r in records) / n,
        "mean_ties": sum(r["tie_count"] for r in records) / n,
        "mean_valid_ornaments": sum(r["valid_ornaments"] for r in records) / n,
        "mean_staggered_beats": sum(r["staggered_beats"] for r in records) / n,
        "mean_variation_score": sum(r["variation_musicality_score"] for r in records) / n,
        "mastery_pct": 100.0 * sum(1 for r in records if r["mastery"]) / n,
        "mean_total_reward": sum(r["total_score"] for r in records) / n,
    }
    if gold_dp_scores is not None and len(gold_dp_scores) == len(records):
        beat_dp = sum(
            1 for r, dp_sc in zip(records, gold_dp_scores) if r["total_score"] > dp_sc + 1e-6
        )
        summary["beat_gold_dp_pct"] = 100.0 * beat_dp / n
    else:
        summary["beat_gold_dp_pct"] = 0.0
    return summary


def evaluate_satb_v2_model(
    model,
    tokenizer,
    eval_rows: list[dict],
    batch_size: int = 6,
    max_new_tokens: int = 320,
) -> dict:
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    records = []
    try:
        for start in range(0, len(eval_rows), batch_size):
            batch = eval_rows[start : start + batch_size]
            prompt_texts = [
                tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
                for r in batch
            ]
            inputs = tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=704,
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            prompt_len = inputs["input_ids"].shape[1]
            decoded = tokenizer.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)

            for raw_text, row in zip(decoded, batch):
                ev = v2.evaluate_satb_v2_cached(
                    raw_text,
                    row["key"],
                    row["chords_json"],
                    row["s_tokens_json"],
                )
                records.append(
                    {
                        "key": row["key"],
                        "chords_json": row["chords_json"],
                        "s_tokens_json": row["s_tokens_json"],
                        "gold_dp_score": row.get("gold_dp_score", 0.0),
                        "completion": raw_text,
                        **ev,
                    }
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    gold_scores = [r.get("gold_dp_score", 0.0) for r in eval_rows]
    summary = _summarize_records(records, gold_scores)
    return {"summary": summary, "records": records}


def evaluate_gold_dp_baseline(eval_rows: list[dict]) -> dict:
    records = []
    for row in eval_rows:
        ev = v2.evaluate_satb_v2_cached(
            row["gold_dp_completion"],
            row["key"],
            row["chords_json"],
            row["s_tokens_json"],
        )
        records.append(ev)
    return _summarize_records(records, [r["total_score"] for r in records])


def print_v2_table(base_s: dict, sft_s: dict, grpo_s: dict | None, gold_s: dict):
    metrics = [
        ("Clean <satb> Format (%)", "clean_format_pct"),
        ("On-Beat Legality (%)", "on_beat_legality_pct"),
        ("Bass Match (%)", "bass_match_pct"),
        ("Chord Completeness (%)", "completeness_pct"),
        ("No Crossing (%)", "no_crossing_pct"),
        ("Zero Parallel 5/8 Pieces (%)", "zero_parallel_pieces_pct"),
        ("Mean Parallel Violations", "mean_parallel_violations"),
        ("Mean Illegal Off-beats", "mean_illegal_offbeats"),
        ("Inner Mobility (%)", "inner_mobility_pct"),
        ("Mean Static Re-Attacks", "mean_static_reattacks"),
        ("Mean Ties", "mean_ties"),
        ("Mean Valid Ornaments", "mean_valid_ornaments"),
        ("Mean Staggered Beats (/16)", "mean_staggered_beats"),
        ("Variation+Musicality (0.30)", "mean_variation_score"),
        ("Mastery Rate (%)", "mastery_pct"),
        ("Mean Total Reward (1.00)", "mean_total_reward"),
        ("Beat Gold DP (%)", "beat_gold_dp_pct"),
    ]
    if grpo_s is None:
        print(f"\n{'Metric':<30} | {'Base':>9} | {'After SFT':>9} | {'Gold DP':>9}")
        print("-" * 66)
        for lbl, k in metrics:
            print(f"{lbl:<30} | {base_s[k]:>9.2f} | {sft_s[k]:>9.2f} | {gold_s[k]:>9.2f}")
    else:
        print(f"\n{'Metric':<30} | {'Base':>9} | {'After SFT':>9} | {'SFT+GRPO':>9} | {'Gold DP':>9}")
        print("-" * 78)
        for lbl, k in metrics:
            print(f"{lbl:<30} | {base_s[k]:>9.2f} | {sft_s[k]:>9.2f} | {grpo_s[k]:>9.2f} | {gold_s[k]:>9.2f}")


def main():
    parser = argparse.ArgumentParser(description="v2 Rhythmic SATB Accompaniment SFT + GRPO")
    parser.add_argument("--model_name", type=str, default="unsloth/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./satb_v2_results")
    parser.add_argument("--sft_epochs", type=int, default=3)
    parser.add_argument("--grpo_steps", type=int, default=120)
    parser.add_argument("--num_sft", type=int, default=600)
    parser.add_argument("--orn_ratio", type=float, default=0.90)
    parser.add_argument("--soundfont", type=str, default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_generations", type=int, default=4)
    args = parser.parse_args()

    from unsloth import FastLanguageModel
    from datasets import Dataset
    import torch
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "sft_checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "grpo_checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "samples"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "final_lora"), exist_ok=True)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading {args.model_name} (dtype={compute_dtype})", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=1024,
        dtype=compute_dtype,
        load_in_4bit=True,
        fast_inference=False,
        max_lora_rank=32,
        gpu_memory_utilization=0.5,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=32,
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(
        f"Building disjoint v2.1 SATB splits ({args.num_sft} SFT "
        f"[{100 - round(100 * args.orn_ratio)}% Tied DP + {round(100 * args.orn_ratio)}% Orn+Tied], "
        "600 GRPO, 30 Eval)...",
        flush=True,
    )
    sft_rows, grpo_rows, eval_rows = v2.build_satb_v2_splits(
        num_sft=args.num_sft, num_grpo=600, num_eval=30, orn_ratio=args.orn_ratio, seed=42
    )
    gold_summary = evaluate_gold_dp_baseline(eval_rows)
    print(f"Splits ready! Gold DP Ref mean reward = {gold_summary['mean_total_reward']:.3f}", flush=True)

    # Stage 0: Base Eval
    print("\n=== Stage 0: Base Model Evaluation ===", flush=True)
    base_eval = evaluate_satb_v2_model(model, tokenizer, eval_rows, batch_size=6)
    with open(os.path.join(args.output_dir, "base_eval.json"), "w", encoding="utf-8") as f:
        json.dump(base_eval, f, ensure_ascii=False, indent=2)
    print("Base Summary:", json.dumps(base_eval["summary"], indent=2), flush=True)

    # Stage 1: SFT Cold-Start
    print(
        f"\n=== Stage 1: SFT Cold-Start ({args.num_sft} pieces x {args.sft_epochs} epochs) ===",
        flush=True,
    )
    sft_ds = Dataset.from_list(
        [
            {
                "text": tokenizer.apply_chat_template(
                    r["messages"], tokenize=False, add_generation_prompt=False
                )
            }
            for r in sft_rows
        ]
    )
    FastLanguageModel.for_training(model)

    sft_kwargs = {
        "output_dir": os.path.join(args.output_dir, "sft_checkpoints"),
        "num_train_epochs": args.sft_epochs,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "warmup_steps": 10,
        "warmup_ratio": 0.1,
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
        "seed": 42,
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
    sft_trainer = SFTTrainer(**{k: v for k, v in sft_trainer_kwargs.items() if k in st_params})
    sft_trainer.train()

    post_sft_eval = evaluate_satb_v2_model(model, tokenizer, eval_rows, batch_size=6)
    with open(os.path.join(args.output_dir, "post_sft_eval.json"), "w", encoding="utf-8") as f:
        json.dump(post_sft_eval, f, ensure_ascii=False, indent=2)
    print_v2_table(base_eval["summary"], post_sft_eval["summary"], None, gold_summary)

    # Stage 2: GRPO RL
    if args.grpo_steps > 0:
        print(f"\n=== Stage 2: GRPO RL ({args.grpo_steps} steps) ===", flush=True)
        grpo_ds = Dataset.from_list(grpo_rows)
        FastLanguageModel.for_training(model)

        grpo_kwargs = {
            "output_dir": os.path.join(args.output_dir, "grpo_checkpoints"),
            "learning_rate": 1.5e-5,
            "warmup_steps": max(1, int(0.1 * args.grpo_steps)),
            "warmup_ratio": 0.1,
            "lr_scheduler_type": "cosine",
            "optim": "paged_adamw_8bit",
            "logging_steps": 5,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "num_generations": args.num_generations,
            "max_completion_length": 320,
            "max_steps": args.grpo_steps,
            "save_steps": 50,
            "save_total_limit": 2,
            "beta": 0.04,
            "temperature": 0.90,
            "max_grad_norm": 1.0,
            "fp16": not torch.cuda.is_bf16_supported(),
            "bf16": torch.cuda.is_bf16_supported(),
            "report_to": "none",
            "seed": 42,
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

        with open(os.path.join(args.output_dir, "grpo_training_log.json"), "w", encoding="utf-8") as f:
            json.dump(grpo_trainer.state.log_history, f, ensure_ascii=False, indent=2)

        post_grpo_eval = evaluate_satb_v2_model(model, tokenizer, eval_rows, batch_size=6)
        with open(os.path.join(args.output_dir, "post_grpo_eval.json"), "w", encoding="utf-8") as f:
            json.dump(post_grpo_eval, f, ensure_ascii=False, indent=2)

        print_v2_table(
            base_eval["summary"],
            post_sft_eval["summary"],
            post_grpo_eval["summary"],
            gold_summary,
        )

    # Export 3 A/B Showcase Pairs (GRPO vs Gold DP)
    FastLanguageModel.for_inference(model)
    samples_dir = os.path.join(args.output_dir, "samples")
    for idx_num, eval_idx in enumerate([0, 1, 4], start=1):
        row = eval_rows[eval_idx]
        chords = json.loads(row["chords_json"])
        s_tokens = json.loads(row["s_tokens_json"])
        prompt_text = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        ev = v2.evaluate_satb_v2(raw, row["key"], chords, s_tokens)
        parsed, _ = v2.extract_satb_v2(raw, expected_beats=len(chords))

        print(
            f"\n=== Showcase {idx_num} (Key={row['key']}) | "
            f"GRPO={ev['total_score']:.3f} (orn={ev['valid_ornaments']}, p_viol={ev['parallel_violations']}) "
            f"vs GoldDP={row['gold_dp_score']:.3f} ===",
            flush=True,
        )
        print(raw, flush=True)

        if parsed is not None:
            b_g, t_g, a_g = parsed
            abc_g = v2.satb_v2_to_abc(row["key"], chords, s_tokens, b_g, t_g, a_g, title=f"Showcase {idx_num} GRPO")
            with open(os.path.join(samples_dir, f"v2_showcase_{idx_num}_{row['key']}_grpo.abc"), "w", encoding="utf-8") as f:
                f.write(abc_g)
            v2.write_satb_v2_midi(
                os.path.join(samples_dir, f"v2_showcase_{idx_num}_{row['key']}_grpo.mid"),
                s_tokens, b_g, t_g, a_g, bpm=104,
            )

        dp_parsed, _ = v2.extract_satb_v2(row["gold_dp_completion"], expected_beats=len(chords))
        if dp_parsed is not None:
            b_d, t_d, a_d = dp_parsed
            abc_d = v2.satb_v2_to_abc(row["key"], chords, s_tokens, b_d, t_d, a_d, title=f"Showcase {idx_num} Gold DP")
            with open(os.path.join(samples_dir, f"v2_showcase_{idx_num}_{row['key']}_gold_dp.abc"), "w", encoding="utf-8") as f:
                f.write(abc_d)
            v2.write_satb_v2_midi(
                os.path.join(samples_dir, f"v2_showcase_{idx_num}_{row['key']}_gold_dp.mid"),
                s_tokens, b_d, t_d, a_d, bpm=104,
            )

    final_dir = os.path.join(args.output_dir, "final_lora")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("Saved final LoRA adapter to:", final_dir, flush=True)

    # Unseen Canon Climax Inference (Greedy + Best-of-4)
    import subprocess
    canon_dir = os.path.join(args.output_dir, "canon_samples")
    os.makedirs(canon_dir, exist_ok=True)
    canon_key = "C"
    canon_chords = ["C", "C", "C", "C", "G", "G", "G", "G7", "Am", "Am", "Em", "Em", "F", "C", "G7", "C"]
    canon_soprano = [
        "G5", "E5-F5", "G5", "E5-F5",
        "G4-A4", "B4-C5", "D5-E5", "F5",
        "E5", "C5-D5", "E5-B4", "B4-A4",
        "A4-C5", "E5-D5", "D5-B4", "C5",
    ]
    canon_row = v2.make_satb_v2_prompt_row(canon_key, canon_chords, canon_soprano)
    c_prompt = tokenizer.apply_chat_template(canon_row["prompt"], tokenize=False, add_generation_prompt=True)

    def _gen_canon(do_sample: bool, seed: int = 42) -> str:
        if do_sample:
            torch.manual_seed(seed)
        c_in = tokenizer(c_prompt, return_tensors="pt").to(model.device)
        kw = {
            "max_new_tokens": 320,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            kw.update({"temperature": 0.7, "top_p": 0.9})
        with torch.no_grad():
            c_out = model.generate(**c_in, **kw)
        return tokenizer.decode(c_out[0][c_in["input_ids"].shape[1] :], skip_special_tokens=True)

    def _export_canon(stem: str, parsed_bta, title: str):
        mid_p = os.path.join(canon_dir, f"{stem}.mid")
        abc_p = os.path.join(canon_dir, f"{stem}.abc")
        wav_p = os.path.join(canon_dir, f"{stem}.wav")
        v2.write_satb_v2_midi(mid_p, canon_soprano, *parsed_bta, bpm=96)
        with open(abc_p, "w", encoding="utf-8") as cf:
            cf.write(v2.satb_v2_to_abc(canon_key, canon_chords, canon_soprano, *parsed_bta, title=title))
        if args.soundfont and os.path.exists(args.soundfont):
            subprocess.run(
                ["fluidsynth", "-ni", "-q", "-F", wav_p, "-r", "44100", args.soundfont, mid_p],
                capture_output=True,
                text=True,
            )

    c_greedy_raw = _gen_canon(do_sample=False)
    c_greedy_ev = v2.evaluate_satb_v2(c_greedy_raw, canon_key, canon_chords, canon_soprano)
    c_greedy_parsed, _ = v2.extract_satb_v2(c_greedy_raw, expected_beats=len(canon_chords))
    print(
        f"\n=== Unseen Canon Greedy (v2.3) | score={c_greedy_ev['total_score']:.4f} "
        f"(orn={c_greedy_ev['valid_ornaments']}, stag={c_greedy_ev['staggered_beats']}, "
        f"p_viol={c_greedy_ev['parallel_violations']}, ties={c_greedy_ev['tie_count']}) ===",
        flush=True,
    )
    print(c_greedy_raw, flush=True)
    if c_greedy_parsed is not None:
        _export_canon("canon_v23_grpo", c_greedy_parsed, "Canon Climax - v2.3 GRPO")

    best_sample = None
    for sd in (1, 2, 3, 4):
        s_raw = _gen_canon(do_sample=True, seed=sd)
        s_ev = v2.evaluate_satb_v2(s_raw, canon_key, canon_chords, canon_soprano)
        s_parsed, _ = v2.extract_satb_v2(s_raw, expected_beats=len(canon_chords))
        print(
            f"Canon Sample seed={sd}: format_ok={s_ev['format_ok']}, score={s_ev['total_score']:.4f}, "
            f"orn={s_ev['valid_ornaments']}, stag={s_ev['staggered_beats']}, p_viol={s_ev['parallel_violations']}",
            flush=True,
        )
        if s_parsed is not None and (best_sample is None or s_ev["total_score"] > best_sample["eval"]["total_score"]):
            best_sample = {"seed": sd, "raw": s_raw, "eval": s_ev, "parsed": s_parsed}

    exported_best4 = False
    if best_sample is not None and (c_greedy_parsed is None or best_sample["eval"]["total_score"] > c_greedy_ev["total_score"] + 0.01):
        stem = "canon_v23_grpo" if c_greedy_parsed is None else "canon_v23_grpo_best4"
        _export_canon(stem, best_sample["parsed"], f"Canon Climax - v2.3 GRPO (seed={best_sample['seed']})")
        exported_best4 = stem == "canon_v23_grpo_best4"
        print(f"\n=== Canon Best-of-4 Sampled (seed={best_sample['seed']}) ===", flush=True)
        print(best_sample["raw"], flush=True)

    with open(os.path.join(args.output_dir, "canon_v23_results.json"), "w", encoding="utf-8") as cf:
        json.dump(
            {
                "key": canon_key,
                "chords": canon_chords,
                "soprano": canon_soprano,
                "bpm": 96,
                "greedy": {"raw": c_greedy_raw, "eval": c_greedy_ev},
                "best_sample": {
                    "seed": best_sample["seed"],
                    "raw": best_sample["raw"],
                    "eval": best_sample["eval"],
                }
                if best_sample
                else None,
                "exported_best4": exported_best4,
            },
            cf,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
