#!/usr/bin/env python3
"""Run trained SATB v2.3 LoRA inference on Pachelbel's Canon climax passage."""

import argparse
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import satb_v2_core as v2  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_DIR = HERE / "checkpoints" / "final_lora_v23"
OUT_DIR = HERE / "demos" / "canon"
DEFAULT_SOUNDFONTS = [
    *([Path(os.environ["SOUNDFONT_PATH"])] if os.environ.get("SOUNDFONT_PATH") else []),
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf2/default-GM.sf2"),
    Path("/opt/homebrew/share/soundfonts/default.sf2"),
    Path("/usr/local/share/soundfonts/default.sf2"),
]
SOUNDFONT = next((p for p in DEFAULT_SOUNDFONTS if p.exists()), DEFAULT_SOUNDFONTS[0])

KEY = "C"
CHORDS = ["C", "C", "C", "C", "G", "G", "G", "G7", "Am", "Am", "Em", "Em", "F", "C", "G7", "C"]
SOPRANO = [
    "G5", "E5-F5", "G5", "E5-F5",
    "G4-A4", "B4-C5", "D5-E5", "F5",
    "E5", "C5-D5", "E5-B4", "B4-A4",
    "A4-C5", "E5-D5", "D5-B4", "C5",
]
BPM = 96


def _render_wav(mid_path: Path, wav_path: Path) -> None:
    cmd = [
        "fluidsynth",
        "-ni",
        "-q",
        "-F",
        str(wav_path),
        "-r",
        "44100",
        str(SOUNDFONT),
        str(mid_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size == 0:
        raise RuntimeError(f"FluidSynth failed on {mid_path}: {res.stderr}")


def _export_variant(
    stem: str,
    b_toks: list[str],
    t_toks: list[str],
    a_toks: list[str],
    title: str,
) -> tuple[Path, Path, Path]:
    mid_path = OUT_DIR / f"{stem}.mid"
    abc_path = OUT_DIR / f"{stem}.abc"
    wav_path = OUT_DIR / f"{stem}.wav"
    v2.write_satb_v2_midi(str(mid_path), SOPRANO, b_toks, t_toks, a_toks, bpm=BPM)
    abc_txt = v2.satb_v2_to_abc(KEY, CHORDS, SOPRANO, b_toks, t_toks, a_toks, title=title)
    abc_path.write_text(abc_txt, encoding="utf-8")
    _render_wav(mid_path, wav_path)
    return mid_path, abc_path, wav_path


def _generate_one(model, tokenizer, prompt_text: str, do_sample: bool, seed: int = 42) -> str:
    if do_sample:
        torch.manual_seed(seed)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    gen_kwargs = {
        "max_new_tokens": 320,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs.update({"temperature": 0.7, "top_p": 0.9})
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def main() -> None:
    global BASE_MODEL_ID, LORA_DIR, OUT_DIR, SOUNDFONT
    parser = argparse.ArgumentParser(description="SATB v2.3 Canon Climax Inference")
    parser.add_argument("--base_model", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--lora_dir", type=str, default=str(LORA_DIR))
    parser.add_argument("--out_dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--soundfont", type=str, default=str(SOUNDFONT))
    args = parser.parse_args()

    BASE_MODEL_ID = args.base_model
    LORA_DIR = Path(args.lora_dir)
    OUT_DIR = Path(args.out_dir)
    SOUNDFONT = Path(args.soundfont)

    assert LORA_DIR.exists(), f"Missing LoRA dir: {LORA_DIR}"
    assert SOUNDFONT.exists(), f"Missing soundfont: {SOUNDFONT}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Gold DP & v2.1 Ornamented+Tied baselines
    dp_bta = v2.solve_gold_dp_v2(KEY, CHORDS, SOPRANO)
    assert dp_bta is not None, "solve_gold_dp_v2 returned None for Canon!"
    b_dp = [v2.midi_to_note(x[0], False) for x in dp_bta]
    t_dp = [v2.midi_to_note(x[1], False) for x in dp_bta]
    a_dp = [v2.midi_to_note(x[2], False) for x in dp_bta]
    ev_dp = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_dp, t_dp, a_dp), KEY, CHORDS, SOPRANO)
    _export_variant("canon_gold_dp", b_dp, t_dp, a_dp, "Canon Climax - Gold DP")

    b_orn, t_orn, a_orn = v2.ornament_gold_dp(KEY, CHORDS, SOPRANO, dp_bta, seed=2026)
    ev_orn = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_orn, t_orn, a_orn), KEY, CHORDS, SOPRANO)
    _export_variant("canon_v21_ornamented", b_orn, t_orn, a_orn, "Canon Climax - v2.1 Ornamented Ref")

    # 2. Load Base Qwen2.5-1.5B-Instruct + trained v2.1 LoRA adapter
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(LORA_DIR))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if torch.cuda.is_available():
        device, load_dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, load_dtype = "mps", torch.float16
    else:
        device, load_dtype = "cpu", torch.float32

    def _load_on(dev: str, dt: torch.dtype):
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=dt)
        base.to(dev)
        mdl = PeftModel.from_pretrained(base, str(LORA_DIR))
        mdl.eval()
        return mdl

    model = _load_on(device, load_dtype)
    print(f"Loaded {BASE_MODEL_ID} + {LORA_DIR.name} on {device} ({load_dtype}) in {time.perf_counter() - t0:.1f}s")

    row = v2.make_satb_v2_prompt_row(KEY, CHORDS, SOPRANO)
    prompt_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)

    # 3. Greedy generation (with clean CPU fallback if accelerator raises)
    try:
        greedy_raw = _generate_one(model, tokenizer, prompt_text, do_sample=False)
    except Exception as exc:
        print(f"{device} generation failed ({exc!r}), falling back to CPU float32...")
        device = "cpu"
        model = _load_on("cpu", torch.float32)
        greedy_raw = _generate_one(model, tokenizer, prompt_text, do_sample=False)

    ev_greedy = v2.evaluate_satb_v2(greedy_raw, KEY, CHORDS, SOPRANO)
    parsed_greedy, _ = v2.extract_satb_v2(greedy_raw, expected_beats=len(CHORDS))
    if parsed_greedy is not None:
        _export_variant("canon_v21_grpo", *parsed_greedy, title="Canon Climax - v2.1 GRPO (Greedy)")

    # 4. Best-of-4 sampled variations
    best_sample = None
    for sd in (1, 2, 3, 4):
        s_raw = _generate_one(model, tokenizer, prompt_text, do_sample=True, seed=sd)
        s_ev = v2.evaluate_satb_v2(s_raw, KEY, CHORDS, SOPRANO)
        s_parsed, _ = v2.extract_satb_v2(s_raw, expected_beats=len(CHORDS))
        print(f"Sample seed={sd}: format_ok={s_ev['format_ok']}, score={s_ev['total_score']:.4f}, p_viol={s_ev['parallel_violations']}, orn={s_ev['valid_ornaments']}, ties={s_ev['tie_count']}")
        if s_parsed is not None and (best_sample is None or s_ev["total_score"] > best_sample["ev"]["total_score"]):
            best_sample = {"seed": sd, "raw": s_raw, "ev": s_ev, "parsed": s_parsed}

    exported_best4 = False
    if best_sample is not None:
        if parsed_greedy is None:
            _export_variant("canon_v21_grpo", *best_sample["parsed"], title=f"Canon Climax - v2.1 GRPO (seed={best_sample['seed']})")
        elif best_sample["ev"]["total_score"] > ev_greedy["total_score"] + 0.01:
            _export_variant("canon_v21_grpo_best4", *best_sample["parsed"], title=f"Canon Climax - v2.1 GRPO Best-of-4 (seed={best_sample['seed']})")
            exported_best4 = True

    print("\n=== Greedy GRPO Completion ===")
    print(greedy_raw)
    if best_sample is not None and (parsed_greedy is None or exported_best4):
        print(f"\n=== Best-of-4 Sampled Completion (seed={best_sample['seed']}) ===")
        print(best_sample["raw"])

    print("\n=== Canon Climax Score Comparison ===")
    cols = [
        ("v2.1 GRPO (Greedy)", ev_greedy),
        ("Gold DP", ev_dp),
        ("v2.1 Orn Ref", ev_orn),
    ]
    if best_sample is not None and (parsed_greedy is None or exported_best4):
        cols.insert(1, (f"GRPO Best4(s={best_sample['seed']})", best_sample["ev"]))

    hdr = f"{'Metric':<26} | " + " | ".join(f"{name:>18}" for name, _ in cols)
    print(hdr)
    print("-" * len(hdr))
    for lbl, fld in [
        ("Total Score (1.00)", "total_score"),
        ("Format OK", "format_ok"),
        ("On-Beat Legality", "on_beat_legality_rate"),
        ("Bass Match", "bass_match_rate"),
        ("Chord Completeness", "completeness_rate"),
        ("No Crossing", "no_crossing_rate"),
        ("Parallel 5/8 Violations", "parallel_violations"),
        ("Static Re-Attack Beats", "static_reattack_beats"),
        ("Ties (~)", "tie_count"),
        ("Valid Ornaments", "valid_ornaments"),
        ("Staggered Beats (/16)", "staggered_beats"),
    ]:
        vals = []
        for _, ev in cols:
            v = ev[fld]
            if isinstance(v, bool):
                vals.append(f"{str(v):>18}")
            elif isinstance(v, float):
                vals.append(f"{v:>18.3f}")
            else:
                vals.append(f"{v:>18d}")
        print(f"{lbl:<26} | " + " | ".join(vals))

    out_json = {
        "key": KEY,
        "chords": CHORDS,
        "soprano": SOPRANO,
        "bpm": BPM,
        "greedy": {"raw": greedy_raw, "eval": ev_greedy},
        "best_sample": {
            "seed": best_sample["seed"],
            "raw": best_sample["raw"],
            "eval": best_sample["ev"],
        }
        if best_sample
        else None,
        "gold_dp": {"eval": ev_dp},
        "v21_ornamented": {"eval": ev_orn},
        "exported_best4": exported_best4,
    }
    (OUT_DIR / "canon_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False))
    print("\nSaved Canon results to:", OUT_DIR)


if __name__ == "__main__":
    main()
