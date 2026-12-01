"""Student-friendly helpers for RLHF Chapter 6 SATB Composer Lab."""

from __future__ import annotations

import copy
import functools
import inspect
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from html import escape
from pathlib import Path
from typing import Callable

import reward_versions as rv
import satb_v2_core as v2

REPO_ROOT = Path(__file__).resolve().parent
STAGE_MANIFEST_PATH = REPO_ROOT / "demos" / "stage_examples" / "stage_examples.json"
DEFAULT_BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

VERSION_LOCAL_DIRS = {
    "v2.0": REPO_ROOT / "checkpoints" / "final_lora_v20",
    "v2.1": REPO_ROOT / "checkpoints" / "final_lora_v21",
    "v2.2": REPO_ROOT / "checkpoints" / "final_lora_v22",
    "v2.3": REPO_ROOT / "checkpoints" / "final_lora_v23",
}

PRESET_MELODIES: dict[str, dict] = {
    "canon_climax": {
        "title": "卡農高潮段 (Pachelbel's Canon Climax, 4-beat chords)",
        "key": "C",
        "bpm": 96,
        "chords": ["C", "C", "C", "C", "G", "G", "G", "G7", "Am", "Am", "Em", "Em", "F", "C", "G7", "C"],
        "soprano": [
            "G5", "E5-F5", "G5", "E5-F5",
            "G4-A4", "B4-C5", "D5-E5", "F5",
            "E5", "C5-D5", "E5-B4", "B4-A4",
            "A4-C5", "E5-D5", "D5-B4", "C5",
        ],
    },
    "pop_1564": {
        "title": "流行 I-V-vi-IV 抒情旋律 (Key: C)",
        "key": "C",
        "bpm": 92,
        "chords": ["C", "C", "C", "C", "G", "G", "G", "G7", "Am", "Am", "Am", "Am", "F", "F", "G7", "C"],
        "soprano": [
            "G5", "E5", "C5-D5", "E5",
            "D5", "B4-C5", "D5", "F5",
            "E5", "C5-D5", "E5", "C5",
            "A4-B4", "C5", "D5-B4", "C5",
        ],
    },
    "minor_baroque": {
        "title": "A 小調巴洛克級進 (Key: Am, 4-beat chords)",
        "key": "Am",
        "bpm": 94,
        "chords": ["Am", "Am", "Am", "Am", "G", "G", "G", "G", "F", "F", "C", "C", "Dm", "E7", "Am", "Am"],
        "soprano": [
            "C5-D5", "E5", "C5-B4", "A4",
            "G4-A4", "B4-A4", "G4-A4", "B4",
            "C5-D5", "C5", "E5-F5", "G5",
            "D5-F5", "D5", "C5", "A4",
        ],
    },
}

_MODEL_CACHE: dict[tuple[str, str, str], tuple[object, object, str]] = {}


def find_soundfont() -> Path | None:
    """Locate an available General MIDI SoundFont (.sf2)."""
    candidates: list[Path] = []
    if os.environ.get("SOUNDFONT_PATH"):
        candidates.append(Path(os.environ["SOUNDFONT_PATH"]))
    candidates.extend(
        [
            REPO_ROOT / "TimGM6mb.sf2",
            Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
            Path("/usr/share/sounds/sf2/default-GM.sf2"),
            Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
            Path("/opt/homebrew/share/soundfonts/default.sf2"),
            Path("/usr/local/share/soundfonts/default.sf2"),
            Path(
                "/Users/tttt1123/.gemini/antigravity/brain/5836e4f2-e121-41ef-b8bc-295b96dc436c/"
                "scratch/audiobox_eval/TimGM6mb.sf2"
            ),
        ]
    )
    return next((p for p in candidates if p.exists()), None)


def render_midi_to_wav(
    mid_path: str | Path,
    wav_path: str | Path,
    soundfont: str | Path | None = None,
) -> tuple[bool, str]:
    """Synthesize a MIDI file into a 44.1 kHz WAV file using FluidSynth."""
    mid_p = Path(mid_path)
    wav_p = Path(wav_path)
    if not mid_p.exists():
        return False, f"找不到 MIDI 檔案：{mid_p}"

    fs_bin = shutil.which("fluidsynth")
    if fs_bin is None:
        return False, "系統未安裝 fluidsynth（Colab 可執行 !apt-get install -y fluidsynth fluid-soundfont-gm）"

    sf_p = Path(soundfont) if soundfont else find_soundfont()
    if sf_p is None or not sf_p.exists():
        return False, "找不到 SoundFont (.sf2)，請設定環境變數 SOUNDFONT_PATH 或安裝 fluid-soundfont-gm。"

    wav_p.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [fs_bin, "-ni", "-q", "-F", str(wav_p), "-r", "44100", str(sf_p), str(mid_p)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not wav_p.exists() or wav_p.stat().st_size == 0:
        return False, f"FluidSynth 轉檔失敗：{res.stderr.strip()}"
    return True, str(wav_p)


def display_audio_player(
    wav_path: str | Path | None = None,
    mid_path: str | Path | None = None,
    title: str = "",
) -> bool:
    """Render an inline Jupyter/Colab audio player (auto-synthesizing WAV from MIDI if needed)."""
    wav_p = Path(wav_path) if wav_path else None
    mid_p = Path(mid_path) if mid_path else None
    if (wav_p is None or not wav_p.exists()) and mid_p is not None and mid_p.exists():
        target_wav = wav_p if wav_p is not None else mid_p.with_suffix(".wav")
        ok, msg = render_midi_to_wav(mid_p, target_wav)
        if ok:
            wav_p = target_wav
        else:
            print(f"[{title}] 無法轉出 WAV：{msg}（MIDI 仍已保存於 {mid_p}）")
            return False

    if wav_p is None or not wav_p.exists():
        print(f"[{title}] 找不到音檔：{wav_p}")
        return False

    try:
        from IPython import get_ipython
        from IPython.display import Audio, HTML, display

        if get_ipython() is not None:
            if title:
                display(HTML(f"<div style='margin:6px 0 2px 0;font-weight:600;'>{title}</div>"))
            display(Audio(str(wav_p)))
            return True
    except Exception:
        pass

    print(f"[Audio Ready] {title}: {wav_p}")
    return True


def show_stage_example(stage_id: str, repo_root: str | Path | None = None) -> dict:
    """Display metrics, hack highlights, and A/B audio players for a given stage (v2.0..v2.3)."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    manifest_p = root / "demos" / "stage_examples" / "stage_examples.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing stage manifest: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if stage_id not in manifest:
        raise ValueError(f"Unknown stage_id {stage_id!r}; expected one of {list(manifest)}")

    entry = manifest[stage_id]
    print(f"=== {entry['title']} ===")
    print(f"關鍵觀察：{entry['lesson']}")
    print(f"調性：{entry['key']} | BPM：{entry['bpm']} | 和弦：{' '.join(entry['chords'])}")
    print(f"Soprano：{' '.join(entry['soprano'])}\n")

    o = entry["orig_eval"]
    v = entry["v23_eval"]
    g = entry["gold_dp_eval"]
    print(f"{'Metric':<26} | {'Gold DP (基準)':>14} | {f'{stage_id} (當版給分)':>18} | {f'{stage_id} (v2.3 統一標準)':>18}")
    print("-" * 86)
    rows = [
        ("Total Score (1.00)", g["total_score"], o["total_score"], v["total_score"]),
        ("Chord Completeness", g["completeness_rate"], o["completeness_rate"], v["completeness_rate"]),
        ("Parallel 5/8 Violations", float(g["parallel_violations"]), float(o["parallel_violations"]), float(v["parallel_violations"])),
        ("Valid Ornaments", float(g["valid_ornaments"]), float(o["valid_ornaments"]), float(v["valid_ornaments"])),
        ("Staggered Beats (/16)", float(g["staggered_beats"]), float(o["staggered_beats"]), float(v["staggered_beats"])),
        ("Ties (~)", 0.0, float(o["tie_count"]), float(v["tie_count"])),
        ("Illegal Off-beats", 0.0, float(o["illegal_offbeats"]), float(v["illegal_offbeats"])),
    ]
    for lbl, g_val, o_val, v_val in rows:
        print(f"{lbl:<26} | {g_val:>14.2f} | {o_val:>18.2f} | {v_val:>18.2f}")

    hacks = entry.get("hacks_detected", {})
    if hacks.get("total_hacks", 0) > 0:
        print(f"\n[抓包] 偵測到 {hacks['total_hacks']} 處 Reward Hacking Token：")
        for h in hacks.get("beat1_ties", []):
            print(f"  - 第 1 拍違規延音：{h}")
        for h in hacks.get("same_pitch_tilde", []):
            print(f"  - 同音高假錯開：{h}")

    print("\n--- 生成四部和聲 (<satb>) ---")
    print(entry["completion"])

    display_audio_player(
        wav_path=root / entry["gold_dp_wav"],
        mid_path=root / entry["gold_dp_mid"],
        title=f"對照組：Gold DP（純四分音符規則最佳解，Total={g['total_score']:.3f}）",
    )
    display_audio_player(
        wav_path=root / entry["grpo_wav"],
        mid_path=root / entry["grpo_mid"],
        title=f"實驗組：{stage_id} GRPO 模型輸出（Total={v['total_score']:.3f}）",
    )
    return entry


def parse_token_list(raw: str | list[str]) -> list[str]:
    """Accept either a Python list of tokens or a whitespace/comma-separated string."""
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    cleaned = str(raw).replace(",", " ")
    return [tok.strip() for tok in cleaned.split() if tok.strip()]


def validate_custom_input(
    key: str,
    chords: str | list[str],
    soprano: str | list[str],
    bpm: int = 96,
) -> tuple[bool, list[str]]:
    """Validate user-entered key, 16-beat chords, and 16-beat soprano with clear Chinese hints."""
    errors: list[str] = []
    if key not in v2.KEY_DIATONIC_PCS:
        errors.append(f"不支援的調性 {key!r}，可用調性為：{sorted(v2.KEY_DIATONIC_PCS.keys())}")

    chord_list = parse_token_list(chords)
    sop_list = parse_token_list(soprano)

    if len(chord_list) != 16:
        errors.append(f"和弦數量必須恰好 16 拍，目前共有 {len(chord_list)} 個：{chord_list}")
    if len(sop_list) != 16:
        errors.append(f"Soprano 旋律必須恰好 16 拍，目前共有 {len(sop_list)} 個：{sop_list}")
    if not (40 <= int(bpm) <= 200):
        errors.append(f"BPM 建議介於 40 到 200 之間，目前為 {bpm}")

    for idx, ch_sym in enumerate(chord_list, start=1):
        try:
            v2.parse_chord(ch_sym)
        except Exception as exc:
            errors.append(f"第 {idx} 拍和弦 {ch_sym!r} 無法解析：{exc}")

    if sop_list:
        if sop_list[0] == "~" or sop_list[0].startswith("~-"):
            errors.append("第 1 拍 Soprano 不可以使用延音符號 `~`。")
        ev = v2.expand_voice_tokens(sop_list)
        if ev is None:
            errors.append("Soprano 音名語法有誤（合法格式例如 `G5`、`E5-F5`、`~`、`~-D5`）。")

    if not errors:
        dp = v2.solve_gold_dp_v2(key, chord_list, sop_list)
        if dp is None:
            errors.append(
                "語法正確，但 Soprano 正拍音與對應和弦不相容或超出和聲可解音域（"
                "請確認每一拍正拍 Soprano 音屬於該拍和弦內音，且音域大致落在 C4–A5）。"
            )

    if errors:
        print("[輸入檢查未通過]")
        for e in errors:
            print(f"  - {e}")
        return False, errors

    print(f"[輸入檢查通過] Key={key}, BPM={bpm}, 16 拍和弦與 Soprano 皆合法且 Gold DP 有解！")
    return True, []


def resolve_lora_source(
    version: str,
    source: str = "auto",
    hf_repo_id: str = "",
    gdrive_urls: dict[str, str] | None = None,
    local_root: str | Path | None = None,
) -> tuple[str, str | None]:
    """Resolve LoRA checkpoint path or HF Hub repo+subfolder.

    Returns (model_or_dir, subfolder_or_None).
    """
    if version not in VERSION_LOCAL_DIRS and not Path(str(version)).exists():
        raise ValueError(f"未知版本 {version!r}，可用版本：{list(VERSION_LOCAL_DIRS.keys())} 或本機資料夾路徑")

    custom_path = Path(str(version))
    if custom_path.exists():
        return str(custom_path), None

    local_dir = (
        Path(local_root) / f"final_lora_{version.replace('.', '')}"
        if local_root
        else VERSION_LOCAL_DIRS[version]
    )

    if source in ("local", "auto") and (local_dir / "adapter_config.json").exists():
        return str(local_dir), None

    if source in ("hf", "auto") and hf_repo_id:
        return hf_repo_id.strip(), version

    if source == "gdrive" and gdrive_urls and version in gdrive_urls:
        try:
            import gdown
        except ImportError as exc:
            raise ImportError("選擇 gdrive 下載需安裝 gdown (`pip install gdown`)。") from exc
        dl_dir = REPO_ROOT / "checkpoints" / f"gdrive_{version.replace('.', '')}"
        dl_dir.mkdir(parents=True, exist_ok=True)
        if not (dl_dir / "adapter_config.json").exists():
            gdown.download_folder(url=gdrive_urls[version], output=str(dl_dir), quiet=False)
        return str(dl_dir), None

    raise FileNotFoundError(
        f"找不到 {version} 的 LoRA 權重（本機路徑 {local_dir} 不存在）。\n"
        "請在 Part 0 設定 HF_REPO_ID（例如 'username/satb-grpo-v2-lab'），或將權重放入 checkpoints/。"
    )


def clear_model_cache() -> None:
    """Unload any cached inference models and reclaim CPU/CUDA/MPS memory."""
    import gc

    if _MODEL_CACHE:
        _MODEL_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def load_satb_model(
    version: str = "v2.3",
    source: str = "auto",
    hf_repo_id: str = "",
    gdrive_urls: dict[str, str] | None = None,
    base_model_id: str = DEFAULT_BASE_MODEL_ID,
) -> tuple[object, object, str]:
    """Load Base Qwen2.5-1.5B-Instruct + LoRA adapter cleanly on CUDA, MPS, or CPU (no Unsloth required)."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    resolved_path, subfolder = resolve_lora_source(
        version=version, source=source, hf_repo_id=hf_repo_id, gdrive_urls=gdrive_urls
    )
    cache_key = (base_model_id, resolved_path, subfolder or "")
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    # Single-slot model cache: evict previous version before loading a new one so Colab RAM/VRAM never OOMs.
    if _MODEL_CACHE:
        clear_model_cache()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok_kwargs = {"subfolder": subfolder} if subfolder else {}
    try:
        tokenizer = AutoTokenizer.from_pretrained(resolved_path, **tok_kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if torch.cuda.is_available():
        device, dt = "cuda", torch.float16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device, dt = "mps", torch.float16
    else:
        device, dt = "cpu", torch.float32

    try:
        base = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dt)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dt)
    base.to(device)
    peft_kwargs = {"subfolder": subfolder} if subfolder else {}
    model = PeftModel.from_pretrained(base, resolved_path, **peft_kwargs)
    model.eval()
    print(
        f"[Loaded {version}] {base_model_id} + {resolved_path}"
        f"{f'/{subfolder}' if subfolder else ''} on {device} ({dt}) in {time.perf_counter() - t0:.1f}s"
    )
    bundle = (model, tokenizer, device)
    _MODEL_CACHE[cache_key] = bundle
    return bundle


def _display_llm_text(title: str, text: str) -> None:
    """Fold long inference text in notebook output and print it in a terminal."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        if get_ipython() is not None:
            display(HTML(
                f"<details><summary>{escape(title)}</summary>"
                f'<pre style="white-space: pre-wrap; overflow-wrap: anywhere;">{escape(text)}</pre>'
                "</details>"
            ))
            return
    except Exception:
        pass
    print(f"{title}\n{text}", flush=True)


def generate_and_export(
    key: str,
    chords: str | list[str],
    soprano: str | list[str],
    version: str = "v2.3",
    model_bundle: tuple[object, object, str] | None = None,
    source: str = "auto",
    hf_repo_id: str = "",
    gdrive_urls: dict[str, str] | None = None,
    bpm: int = 96,
    best_of: int = 2,
    out_dir: str | Path = "lab_outputs",
    prefix: str | None = None,
    render_wav: bool = True,
    config: dict | None = None,
    custom_bonus_fn: Callable[[dict, list[str], list[str], list[str]], float] | None = None,
    show_progress: bool = False,
    show_llm_io: bool = False,
) -> dict:
    """Generate accompaniment with Gold DP or a LoRA model, evaluate, and export MIDI/ABC/WAV."""
    chord_list = parse_token_list(chords)
    sop_list = parse_token_list(soprano)
    ok, errs = validate_custom_input(key, chord_list, sop_list, bpm=bpm)
    if not ok:
        raise ValueError("; ".join(errs))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = prefix or f"{version.replace('.', '')}_{key}"
    prefer_flats = key in v2.KEY_PREFER_FLATS

    if version == "gold_dp":
        if show_llm_io:
            print("[gold_dp] Gold DP 用 dynamic programming 求解 Bass、Tenor、Alto。", flush=True)
        dp_bta = v2.solve_gold_dp_v2(key, chord_list, sop_list)
        assert dp_bta is not None
        b_toks = [v2.midi_to_note(x[0], prefer_flats) for x in dp_bta]
        t_toks = [v2.midi_to_note(x[1], prefer_flats) for x in dp_bta]
        a_toks = [v2.midi_to_note(x[2], prefer_flats) for x in dp_bta]
        raw = v2.format_satb_v2_completion(b_toks, t_toks, a_toks)
        ev = rv.evaluate_with_config(raw, key, chord_list, sop_list, config=config, custom_bonus_fn=custom_bonus_fn)
        parsed = (b_toks, t_toks, a_toks)
    else:
        import torch

        if (show_progress or show_llm_io) and model_bundle is None:
            print(f"[{version}] 準備推論模型…", flush=True)
        bundle = model_bundle or load_satb_model(
            version=version, source=source, hf_repo_id=hf_repo_id, gdrive_urls=gdrive_urls
        )
        model, tokenizer, _ = bundle
        row = v2.make_satb_v2_prompt_row(key, chord_list, sop_list)
        prompt_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        prompt_length = inputs["input_ids"].shape[1]
        if show_llm_io:
            print(
                f"\nLLM 輸入｜版本 {version}｜裝置 {model.device}｜調性 {key}｜{prompt_length} tokens\n"
                f"輸入是 {len(chord_list)} 拍和弦與 Soprano，模型補寫 Bass、Tenor、Alto。"
                f"BPM {bpm} 用於後續音檔匯出。",
                flush=True,
            )
            _display_llm_text("完整 prompt（套用 chat template 後）", prompt_text)
            print("模型呼叫\n    out_ids = model.generate(**inputs, **gen_kwargs)", flush=True)

        candidates = []
        # 1 greedy + `best_of` sampled candidates
        candidate_count = max(1, 1 + int(best_of))
        for idx in range(candidate_count):
            seed = 100 + idx if idx > 0 else None
            do_sample = seed is not None
            if seed is not None:
                torch.manual_seed(seed)
            gen_kwargs = {
                "max_new_tokens": 320,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs.update({"temperature": 0.75, "top_p": 0.9})
            if show_progress or show_llm_io:
                mode = "sampling" if do_sample else "greedy"
                label = f"[{version}] 候選 {idx + 1}/{candidate_count} ({mode})"
                if show_llm_io:
                    params = ", ".join(f"{name}={value!r}" for name, value in gen_kwargs.items())
                    if seed is not None:
                        params += f", seed={seed}"
                    print(f"{label} 開始生成，{params}", flush=True)
                else:
                    print(f"{label} 開始生成…", flush=True)
                started = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0][prompt_length:]
            if show_progress or show_llm_io:
                elapsed = time.perf_counter() - started
            if show_progress and not show_llm_io:
                print(f"{label} 完成，{len(new_ids)} tokens，{elapsed:.1f} 秒", flush=True)
            cand_raw = tokenizer.decode(new_ids, skip_special_tokens=True)
            cand_ev = rv.evaluate_with_config(
                cand_raw, key, chord_list, sop_list, config=config, custom_bonus_fn=custom_bonus_fn
            )
            cand_parsed, _ = v2.extract_satb_v2(cand_raw, expected_beats=len(chord_list))
            can_parse = cand_parsed is not None
            score = cand_ev["total_score"]
            candidates.append((score, can_parse, cand_raw, cand_ev, cand_parsed, idx + 1))
            if show_llm_io:
                if idx == 0:
                    print(
                        "解碼輸出｜模型回傳輸入與新增 token，先依輸入長度切出新增部分，再解碼。\n"
                        '    prompt_length = inputs["input_ids"].shape[1]\n'
                        "    new_ids = out_ids[0][prompt_length:]\n"
                        "    cand_raw = tokenizer.decode(new_ids, skip_special_tokens=True)",
                        flush=True,
                    )
                status = "可解析" if can_parse else "無法解析"
                print(
                    f"{label} 完成，{len(new_ids)} tokens，{elapsed:.1f} 秒，"
                    f"SATB {status}，reward={score:.3f}",
                    flush=True,
                )
                _display_llm_text(f"候選 {idx + 1} 原始解碼文字", cand_raw)

        candidates.sort(key=lambda x: (x[1], x[0]), reverse=True)
        score, _, raw, ev, parsed, selected = candidates[0]
        if show_llm_io:
            print("選擇規則｜優先採用可解析的候選，再比較 reward，同分時採用先生成的候選。", flush=True)
            if parsed is None:
                print(f"無法解析任何候選。候選 {selected} 僅供檢視，無可匯出的結果。", flush=True)
            else:
                print(f"採用候選 {selected}，reward={score:.3f}。", flush=True)

    mid_file = out_path / f"{stem}.mid"
    abc_file = out_path / f"{stem}.abc"
    wav_file = out_path / f"{stem}.wav"
    wav_ok = False
    if parsed is not None:
        b_toks, t_toks, a_toks = parsed
        v2.write_satb_v2_midi(str(mid_file), sop_list, b_toks, t_toks, a_toks, bpm=bpm)
        abc_file.write_text(
            v2.satb_v2_to_abc(key, chord_list, sop_list, b_toks, t_toks, a_toks, title=f"SATB ({version})"),
            encoding="utf-8",
        )
        if render_wav:
            wav_ok, _ = render_midi_to_wav(mid_file, wav_file)

    hacks = rv.detect_v21_hacks(raw, expected_beats=len(chord_list))
    return {
        "version": version,
        "key": key,
        "bpm": bpm,
        "raw": raw,
        "parsed": parsed,
        "eval": ev,
        "hacks": hacks,
        "mid_path": str(mid_file) if parsed is not None else None,
        "abc_path": str(abc_file) if parsed is not None else None,
        "wav_path": str(wav_file) if (parsed is not None and wav_ok) else None,
    }


def _filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    valid = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    if "warmup_steps" in filtered and "warmup_ratio" in filtered:
        filtered.pop("warmup_ratio")
    if "max_length" in filtered and "max_seq_length" in filtered:
        filtered.pop("max_seq_length")
    return filtered


def run_stage_training(
    version: str = "v2.3",
    full_train: bool = False,
    custom_config: dict | None = None,
    custom_bonus_fn: Callable[[dict, list[str], list[str], list[str]], float] | None = None,
    init_lora_version: str | None = None,
    from_scratch: bool = False,
    hf_repo_id: str = "",
    output_dir: str | Path = "student_runs",
    grpo_steps_override: int | None = None,
) -> dict:
    """Train or fine-tune a stage/custom SATB GRPO LoRA model (requires CUDA GPU + Unsloth)."""
    import gc
    import torch

    clear_model_cache()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "偵測不到 NVIDIA CUDA GPU！訓練需要開啟 Google Colab「T4 GPU」執行階段；"
            "如果只想聽範例或用預訓權重生成 WAV，請把 MODE 設為 'pretrained'。"
        )
    try:
        from unsloth import FastLanguageModel
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise ImportError(
            "缺少訓練套件 unsloth / trl / datasets。請先將 Part 0 的 `ENABLE_TRAINING_DEPS = True` 並重新執行安裝 Cell。"
        ) from exc

    cfg = copy.deepcopy(custom_config) if custom_config else rv.get_reward_preset(version)
    reward_funcs = rv.make_trl_reward_funcs(config=cfg, custom_bonus_fn=custom_bonus_fn)

    out_root = Path(output_dir) / f"{version.replace('.', '')}_{'full' if full_train else 'quick'}"
    out_root.mkdir(parents=True, exist_ok=True)
    final_lora_dir = out_root / "final_lora"
    final_lora_dir.mkdir(parents=True, exist_ok=True)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
    os.environ.setdefault("UNSLOTH_DECODE_CUDA_GRAPHS", "0")

    # Decide starting checkpoint: continue from existing LoRA (Part 6 default) or train from base
    resume_lora = init_lora_version
    if custom_config is not None and not from_scratch and resume_lora is None:
        resume_lora = "v2.3"

    if resume_lora is not None and not from_scratch:
        lora_path, subfolder = resolve_lora_source(resume_lora, source="auto", hf_repo_id=hf_repo_id)
        if subfolder:
            from huggingface_hub import snapshot_download

            dl = snapshot_download(repo_id=hf_repo_id, allow_patterns=[f"{subfolder}/*"])
            lora_path = str(Path(dl) / subfolder)
        print(f"[Track B Continuation] Resuming from {lora_path} ...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=lora_path,
            max_seq_length=1024,
            dtype=compute_dtype,
            load_in_4bit=True,
            fast_inference=False,
            max_lora_rank=32,
            gpu_memory_utilization=0.5,
        )
        FastLanguageModel.for_training(model)
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
        run_sft = False
    else:
        print(f"[From Scratch] Loading unsloth/Qwen2.5-1.5B-Instruct (dtype={compute_dtype})...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="unsloth/Qwen2.5-1.5B-Instruct",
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
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=32,
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
        run_sft = True

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    n_sft = 600 if full_train else 150
    sft_epochs = 3 if full_train else 2
    n_grpo = 600 if full_train else 200
    grpo_steps = grpo_steps_override or (120 if full_train else (40 if not run_sft else 30))
    n_eval = 30 if full_train else 12
    orn_ratio = float(cfg.get("sft_orn_ratio", 0.90))

    sft_rows, grpo_rows, eval_rows = v2.build_satb_v2_splits(
        num_sft=n_sft, num_grpo=n_grpo, num_eval=n_eval, orn_ratio=orn_ratio, seed=42
    )

    if run_sft:
        print(f"=== Stage 1: SFT ({n_sft} pieces x {sft_epochs} epochs, orn_ratio={orn_ratio:.2f}) ===")
        sft_ds = Dataset.from_list(
            [
                {"text": tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)}
                for r in sft_rows
            ]
        )
        FastLanguageModel.for_training(model)
        sft_args = SFTConfig(
            **_filter_kwargs(
                SFTConfig,
                {
                    "output_dir": str(out_root / "sft_ckpt"),
                    "num_train_epochs": sft_epochs,
                    "per_device_train_batch_size": 4,
                    "gradient_accumulation_steps": 4,
                    "learning_rate": 2e-4,
                    "warmup_steps": 5,
                    "lr_scheduler_type": "cosine",
                    "optim": "paged_adamw_8bit",
                    "logging_steps": 10,
                    "save_strategy": "no",
                    "fp16": not torch.cuda.is_bf16_supported(),
                    "bf16": torch.cuda.is_bf16_supported(),
                    "dataset_text_field": "text",
                    "max_length": 1024,
                    "max_seq_length": 1024,
                    "packing": False,
                    "report_to": "none",
                    "seed": 42,
                },
            )
        )
        st_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
        st_kw = {"model": model, "processing_class": tokenizer, "tokenizer": tokenizer, "train_dataset": sft_ds, "args": sft_args}
        if "processing_class" in st_params:
            st_kw.pop("tokenizer", None)
        else:
            st_kw.pop("processing_class", None)
        SFTTrainer(**{k: v for k, v in st_kw.items() if k in st_params}).train()

    print(f"=== Stage 2: GRPO RL ({grpo_steps} steps) ===")
    FastLanguageModel.for_training(model)
    grpo_args = GRPOConfig(
        **_filter_kwargs(
            GRPOConfig,
            {
                "output_dir": str(out_root / "grpo_ckpt"),
                "learning_rate": 1.5e-5,
                "warmup_steps": max(1, int(0.1 * grpo_steps)),
                "lr_scheduler_type": "cosine",
                "optim": "paged_adamw_8bit",
                "logging_steps": 5,
                "per_device_train_batch_size": 4,
                "gradient_accumulation_steps": 2,
                "num_generations": 4,
                "max_completion_length": 320,
                "max_steps": grpo_steps,
                "save_strategy": "no",
                "beta": 0.04,
                "temperature": 0.90,
                "max_grad_norm": 1.0,
                "fp16": not torch.cuda.is_bf16_supported(),
                "bf16": torch.cuda.is_bf16_supported(),
                "report_to": "none",
                "seed": 42,
            },
        )
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=Dataset.from_list(grpo_rows),
    )
    trainer.train()

    model.save_pretrained(str(final_lora_dir))
    tokenizer.save_pretrained(str(final_lora_dir))
    log_hist = trainer.state.log_history
    (out_root / "grpo_training_log.json").write_text(json.dumps(log_hist, indent=2), encoding="utf-8")

    # Quick eval under both the target config and v2.3 unified standard
    FastLanguageModel.for_inference(model)
    orig_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    records = []
    try:
        for i in range(0, len(eval_rows), 6):
            batch = eval_rows[i : i + 6]
            prompts = [tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in batch]
            inp = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=704).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inp, max_new_tokens=320, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            decs = tokenizer.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
            for raw, row in zip(decs, batch):
                ch = json.loads(row["chords_json"])
                sp = json.loads(row["s_tokens_json"])
                records.append(rv.evaluate_with_config(raw, row["key"], ch, sp, config=cfg, custom_bonus_fn=custom_bonus_fn))
    finally:
        tokenizer.padding_side = orig_pad

    n = max(1, len(records))
    summary = {
        "n": len(records),
        "clean_format_pct": 100.0 * sum(1 for r in records if r["is_clean"]) / n,
        "completeness_pct": 100.0 * sum(r["completeness_rate"] for r in records) / n,
        "mean_parallel_violations": sum(r["parallel_violations"] for r in records) / n,
        "mean_illegal_offbeats": sum(r["illegal_offbeats"] for r in records) / n,
        "mean_valid_ornaments": sum(r["valid_ornaments"] for r in records) / n,
        "mean_staggered_beats": sum(r["staggered_beats"] for r in records) / n,
        "mean_total_reward": sum(r["total_score"] for r in records) / n,
    }
    print(f"\n[訓練完成] Saved LoRA to {final_lora_dir}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"lora_dir": str(final_lora_dir), "summary": summary, "log_history": log_hist}


def plot_reward_curve(log_history: list[dict], title: str = "GRPO Reward Curve") -> None:
    """Plot GRPO reward progression over steps."""
    import matplotlib.pyplot as plt

    steps = [x["step"] for x in log_history if "reward" in x and "step" in x]
    rewards = [x["reward"] for x in log_history if "reward" in x and "step" in x]
    if not steps:
        print("Log 中找不到 reward 紀錄。")
        return
    plt.figure(figsize=(8, 3.8))
    plt.plot(steps, rewards, marker="o", linewidth=2)
    plt.title(title)
    plt.xlabel("GRPO Step")
    plt.ylabel("Mean Total Reward")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def package_submission(
    file_paths: list[str | Path | None],
    zip_path: str | Path,
    auto_download_colab: bool = True,
    *,
    require_all: bool = False,
) -> Path:
    """Publish a ZIP after writing it. Optionally require every artifact to be nonempty."""
    zp = Path(zip_path)
    zp.parent.mkdir(parents=True, exist_ok=True)
    added: list[str] = []
    with tempfile.TemporaryDirectory(dir=zp.parent) as staging:
        staged_zip = Path(staging) / zp.name
        with zipfile.ZipFile(staged_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in file_paths:
                fp = Path(path) if path else None
                if fp is None or not fp.is_file() or (require_all and fp.stat().st_size == 0):
                    if require_all:
                        raise FileNotFoundError(f"打包時找不到完整的檔案：{path}")
                    continue
                zf.write(fp, arcname=fp.name)
                added.append(fp.name)
        staged_zip.replace(zp)
    print(f"[打包完成] {zp}（共納入 {len(added)} 個檔案：{', '.join(added)}）")
    if auto_download_colab:
        try:
            from google.colab import files as colab_files

            colab_files.download(str(zp))
        except Exception:
            pass
    return zp
