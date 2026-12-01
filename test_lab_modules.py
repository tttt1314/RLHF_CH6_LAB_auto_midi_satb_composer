#!/usr/bin/env python3
"""Unit tests for student lab modules: reward_versions, lab_utils, stage_examples, and notebook."""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import zipfile
from contextlib import nullcontext, redirect_stdout
from html import escape
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lab_utils as lu  # noqa: E402
import reward_versions as rv  # noqa: E402
import satb_v2_core as v2  # noqa: E402


def test_reward_versions_parity_and_stages() -> None:
    key = "C"
    chords = ["C", "C", "G/B", "G/B", "Am", "Am", "Em", "Em", "F", "F", "C", "C", "Dm", "G7", "C", "C"]
    sop = ["E5", "E5-F5", "G5", "D5-E5", "C5", "C5-D5", "B4", "B4-G4", "A4", "A4-B4", "C5", "G4-A4", "F4-A4", "D5-B4", "C5", "~"]
    dp_bta = v2.solve_gold_dp_v2(key, chords, sop)
    assert dp_bta is not None
    b_orn, t_orn, a_orn = v2.ornament_gold_dp(key, chords, sop, dp_bta, seed=42)
    comp = v2.format_satb_v2_completion(b_orn, t_orn, a_orn)

    # 1. Exact v2.3 parity
    ev_core = v2.evaluate_satb_v2(comp, key, chords, sop)
    ev_cfg = rv.evaluate_with_config(comp, key, chords, sop, config=rv.get_reward_preset("v2.3"))
    assert abs(ev_core["total_score"] - ev_cfg["total_score"]) < 1e-9
    assert ev_cfg["valid_ornaments"] == ev_core["valid_ornaments"]

    # 2. v2.0 cliff checks: 2 violations vs 4 violations both produce equal cliff parallel contribution
    b_dp = [v2.midi_to_note(x[0], False) for x in dp_bta]
    t_dp = [v2.midi_to_note(x[1], False) for x in dp_bta]
    a_dp = [v2.midi_to_note(x[2], False) for x in dp_bta]
    assert rv.REWARD_PRESETS["v2.0"]["parallel_mode"] == "cliff"

    # 3. v2.1 hack detector catches Beat-1 ~ and ~-same-pitch
    hack_lines = [
        "<satb>",
        "1: B=C3 T=~ A=G4",
        "2: B=C3 T=E3 A=~-G4",
    ] + [f"{i}: B=C3 T=E3 A=G4" for i in range(3, 17)] + ["</satb>"]
    hacks = rv.detect_v21_hacks("\n".join(hack_lines))
    assert len(hacks["beat1_ties"]) == 1
    assert len(hacks["same_pitch_tilde"]) == 1
    assert hacks["total_hacks"] == 2

    # 4. v2.2 risk-aversion sanity check vs v2.3 risk-symmetry
    rep22 = rv.run_reward_sanity_check(config=rv.get_reward_preset("v2.2"), verbose=False)
    lazy22 = rep22["cases"]["Lazy Ties (零裝飾躺平)"]["total_score"]
    miss22 = rep22["cases"]["1 Illegal Offbeat (試錯一次失誤)"]["total_score"]
    assert (lazy22 - miss22) > 0.09, f"Expected v2.2 cliff penalty gap, got {lazy22 - miss22}"

    rep23 = rv.run_reward_sanity_check(config=rv.get_reward_preset("v2.3"), verbose=False)
    assert not rep23["warnings"], f"Unexpected v2.3 warnings: {rep23['warnings']}"

    # 5. Custom bonus clamping + TRL reward funcs length
    ev_clamp = rv.evaluate_with_config(
        comp, key, chords, sop,
        custom_bonus_fn=lambda ev, b, t, a: 99.0,
    )
    assert abs(ev_clamp["custom_bonus"] - 0.25) < 1e-9
    funcs = rv.make_trl_reward_funcs(custom_bonus_fn=lambda ev, b, t, a: 0.03)
    assert len(funcs) == 5
    print("[PASS] test_reward_versions_parity_and_stages")


def test_lab_utils_and_presets() -> None:
    for name, p in lu.PRESET_MELODIES.items():
        ok, errs = lu.validate_custom_input(p["key"], p["chords"], p["soprano"], bpm=p["bpm"])
        assert ok, f"Preset {name} failed validation: {errs}"

    bad_ok, bad_errs = lu.validate_custom_input("C", ["C"] * 15, ["C5"] * 16, bpm=96)
    assert not bad_ok and len(bad_errs) >= 1

    bad_tie, _ = lu.validate_custom_input("C", ["C"] * 16, ["~"] + ["C5"] * 15, bpm=96)
    assert not bad_tie

    with tempfile.TemporaryDirectory() as tmp:
        p = lu.PRESET_MELODIES["canon_climax"]
        res = lu.generate_and_export(
            key=p["key"],
            chords=p["chords"],
            soprano=p["soprano"],
            version="gold_dp",
            bpm=p["bpm"],
            out_dir=tmp,
            prefix="test_dp",
            render_wav=False,
        )
        assert res["eval"]["format_ok"]
        assert res["mid_path"] and Path(res["mid_path"]).exists()
        assert res["abc_path"] and Path(res["abc_path"]).exists()
        zp = lu.package_submission([res["mid_path"], res["abc_path"]], Path(tmp) / "sub.zip")
        assert zp.exists() and zp.stat().st_size > 0
    lu.clear_model_cache()
    print("[PASS] test_lab_utils_and_presets")


def test_llm_io_trace() -> None:
    preset = lu.PRESET_MELODIES["canon_climax"]
    key, chords, soprano = (preset[field] for field in ("key", "chords", "soprano"))
    solution = v2.solve_gold_dp_v2(key, chords, soprano)
    assert solution is not None
    bass, tenor, alto = ([v2.midi_to_note(beat[i], False) for beat in solution] for i in range(3))
    valid = v2.format_satb_v2_completion(bass, tenor, alto)
    tied = valid + "\n<extra>&候選"
    invalid = "<satb>無法解析 & 不應成為 HTML</satb>"
    messages = v2.make_satb_v2_prompt_row(key, chords, soprano)["prompt"]
    template = "\n".join(f"<{message['role']}>\n{message['content']}" for message in messages)
    template += "\n<assistant>"

    class FakeInputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    prompt_ids = [12, 34, 56, 78]
    input_ids = SimpleNamespace(shape=(1, len(prompt_ids)))
    inputs = FakeInputs(input_ids=input_ids, attention_mask=SimpleNamespace(shape=input_ids.shape))

    def run(out_dir, completions, *, trace, rich, best_of):
        displayed = []
        stdout = StringIO()
        generation_calls = []
        seeds = []
        suffixes = [[100 + i] * (i + 2) for i in range(len(completions))]

        class FakeTokenizer:
            pad_token_id = 1
            eos_token_id = 2

            def apply_chat_template(self, prompt, *, tokenize, add_generation_prompt):
                assert prompt == messages and not tokenize and add_generation_prompt
                return template

            def __call__(self, text, *, return_tensors):
                assert text == template and return_tensors == "pt"
                return inputs

            def decode(self, tokens, *, skip_special_tokens):
                assert skip_special_tokens
                return completions[suffixes.index(tokens)]

        class FakeModel:
            device = "cpu"
            dtype = "torch.float32"

            def generate(self, **kwargs):
                if trace:
                    output = "".join(displayed) if rich else stdout.getvalue()
                    assert (escape(template) if rich else template) in output
                index = len(generation_calls)
                generation_calls.append(kwargs)
                return [prompt_ids + suffixes[index]]

        modules = {
            "torch": SimpleNamespace(manual_seed=seeds.append, no_grad=nullcontext),
            "IPython": SimpleNamespace(get_ipython=lambda: object() if rich else None),
            "IPython.display": SimpleNamespace(HTML=str, display=displayed.append),
        }
        # The malformed candidate has higher reward. The two parseable candidates tie.
        # format_ok is deliberately false to distinguish format checks from parseability.
        def evaluate(raw, *_args, **_kwargs):
            return {"total_score": 0.9 if raw == invalid else 0.4, "format_ok": False}

        with (
            patch.dict(sys.modules, modules),
            patch.object(rv, "evaluate_with_config", side_effect=evaluate) as reward,
            redirect_stdout(stdout),
        ):
            trace_option = {"show_llm_io": True} if trace else {}
            result = lu.generate_and_export(
                key, chords, soprano, bpm=preset["bpm"], best_of=best_of,
                model_bundle=(FakeModel(), FakeTokenizer(), "cpu"),
                out_dir=out_dir, render_wav=False, **trace_option,
            )
        assert [call.args[0] for call in reward.call_args_list] == list(completions)
        expected_calls = [
            {**inputs, "max_new_tokens": 320, "pad_token_id": 1, "eos_token_id": 2, "do_sample": i > 0}
            for i in range(len(completions))
        ]
        for call in expected_calls[1:]:
            call.update(temperature=0.75, top_p=0.9)
        assert generation_calls == expected_calls and seeds == list(range(101, 100 + len(completions)))
        return result, stdout.getvalue(), "".join(displayed)

    with tempfile.TemporaryDirectory() as tmp:
        results, stdout, html = run(tmp, [invalid, valid, tied], trace=True, rich=True, best_of=2)
        quiet, quiet_stdout, quiet_html = run(tmp, [invalid, valid, tied], trace=False, rich=True, best_of=2)
        assert results == quiet and not quiet_html
        assert template not in quiet_stdout and "model.generate" not in quiet_stdout
        assert results["raw"] == valid and results["parsed"] == v2.extract_satb_v2(valid)[0]
        assert html.count("<details") == html.count("</details>") == 4
        assert all(" open" not in tag.split(">")[0] for tag in html.split("<details")[1:])
        assert all(escape(value) in html for value in (template, invalid, valid, tied))
        assert "<satb>" not in html and "<assistant>" not in html
        io_trace = stdout + html
        for value in (
            "4 tokens", "max_new_tokens=320", "temperature=0.75", "top_p=0.9",
            "seed=101", "seed=102", "SATB 無法解析，reward=0.900",
            "SATB 可解析，reward=0.400", "採用候選 2",
        ):
            assert value in io_trace

        greedy, text, no_html = run(tmp, [valid], trace=True, rich=False, best_of=0)
        assert not no_html and greedy["raw"] == valid
        assert template in text and valid in text
        assert "model.generate(**inputs, **gen_kwargs)" in text and "tokenizer.decode" in text
        assert "採用候選 1" in text and all(value not in text for value in ("temperature=", "top_p=", "seed="))

        failed, text, _ = run(tmp, [invalid], trace=True, rich=False, best_of=0)
        assert invalid in text and "無法解析任何候選" in text
        assert failed["parsed"] is None
        assert all(failed[field] is None for field in ("mid_path", "abc_path", "wav_path"))
    print("[PASS] test_llm_io_trace")


def test_stage_examples_and_notebook() -> None:
    manifest_p = REPO_ROOT / "demos" / "stage_examples" / "stage_examples.json"
    assert manifest_p.exists(), f"Missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for sid in ("v2.0", "v2.1", "v2.2", "v2.3"):
        assert sid in manifest, f"Missing stage {sid}"
        e = manifest[sid]
        assert (REPO_ROOT / e["grpo_mid"]).exists()
        assert (REPO_ROOT / e["grpo_abc"]).exists()
        assert (REPO_ROOT / e["gold_dp_mid"]).exists()
        assert (REPO_ROOT / e["gold_dp_abc"]).exists()
    assert manifest["v2.1"]["hacks_detected"]["total_hacks"] >= 1

    expected_assets = {
        "counterpoint_staff_intro.png",
        "satb_sft_grpo_pipeline.png",
        "grpo_architecture_clean.png",
        "reward_cliff_curve.png",
        "risk_aversion_tree.png",
    }
    for fname in expected_assets:
        img_p = REPO_ROOT / "assets" / fname
        assert img_p.exists() and img_p.stat().st_size > 10_000, f"Missing or tiny asset: {img_p}"

    nb_path = REPO_ROOT / "notebooks" / "RLHF_CH6_LAB_SATB_Composer.ipynb"
    assert nb_path.exists(), f"Missing {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "```mermaid" not in all_md.lower(), "Colab does not render raw mermaid blocks!"
    assert "attachment:" not in all_md, "Use public GitHub raw HTTPS URLs for Colab image compatibility!"
    assert not any(ord(ch) < 32 and ch != "\n" for ch in all_md), "Found unescaped ASCII control char in Markdown!"
    assert "\\mathcal{" not in all_md and "\\mathbb{" not in all_md, "Avoid fragile \\mathcal / \\mathbb glyphs on Colab!"
    assert "https://www.youtube.com/watch?v=HHmwrxxKnhY&t=1271s" in all_md
    assert "J_{\\mathrm{GRPO}}" in all_md
    raw_base = "https://raw.githubusercontent.com/tttt1314/RLHF_CH6_LAB_auto_midi_satb_composer/main/assets/"
    for fname in expected_assets:
        assert f"{raw_base}{fname}" in all_md, f"Missing raw GitHub URL for {fname}"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 14
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        # Filter IPython shell/magic lines before ast.parse
        clean_lines = [
            line for line in src.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        ]
        ast.parse("\n".join(clean_lines), filename=f"student_nb_cell_{idx}")
    print(f"[PASS] test_stage_examples_and_notebook ({len(nb['cells'])} cells, {len(code_cells)} code cells AST OK, 5 raw HTTPS PNGs verified)")


def test_notebook_track_a_submission_guards() -> None:
    notebook_path = REPO_ROOT / "notebooks" / "RLHF_CH6_LAB_SATB_Composer.ipynb"
    cells = json.loads(notebook_path.read_text(encoding="utf-8"))["cells"]
    sources = {
        cell["source"][0].split("：", 1)[0].removeprefix("#@title Part "): "".join(cell["source"])
        for cell in cells if cell["cell_type"] == "code"
    }
    generate, package, compare = (sources[part] for part in ("5-3", "5-4", "6-4"))
    check = TestCase()
    inputs = ("C", 96, ("C",) * 16, ("C5",) * 16)
    scope = dict(lu=lu, Path=Path, MY_KEY=inputs[0], MY_BPM=inputs[1],
                 MY_CHORDS=inputs[2], MY_SOPRANO=inputs[3])
    exec(compare, {})
    with check.assertRaisesRegex(RuntimeError, "先完成 Part 5-3"):
        exec(package, scope)
    for selection in (" , ", "v9"):
        scope["TRACK_A_RUN"] = {"inputs": inputs, "versions": ("gold_dp",)}
        with check.assertRaises(ValueError):
            exec(generate.replace('"gold_dp, v2.3"', json.dumps(selection), 1), scope)
        assert scope["TRACK_A_RUN"] is None and not scope["TRACK_A_RESULTS"]

    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            out = Path("lab_outputs/track_a")
            out.mkdir(parents=True)
            files = {}
            for key, extension in (("mid_path", "mid"), ("abc_path", "abc"), ("wav_path", "wav")):
                path = out / f"my_gold_dp_C.{extension}"
                path.write_bytes(b"test artifact")
                files[key] = str(path)
            scope["TRACK_A_RUN"] = {"inputs": inputs, "versions": ("gold_dp", "v2.3")}
            scope["TRACK_A_RESULTS"] = {
                "gold_dp": {**files, "eval": {}, "raw": "", "hacks": {}},
            }
            with check.assertRaisesRegex(FileNotFoundError, "v2.3 的 WAV"):
                exec(package, scope)
            zip_path = Path("lab_outputs/trackA_submission.zip")
            assert not zip_path.exists()

            scope["TRACK_A_RUN"] = {"inputs": inputs, "versions": ("gold_dp",)}
            exec(package, scope)
            with zipfile.ZipFile(zip_path) as archive:
                assert archive.testzip() is None
                assert set(archive.namelist()) == {"trackA_summary.json"} | {Path(p).name for p in files.values()}
            previous_archive = zip_path.read_bytes()
            with check.assertRaises(FileNotFoundError):
                lu.package_submission([files["mid_path"], out / "missing.wav"], zip_path, require_all=True)
            assert zip_path.read_bytes() == previous_archive

            Path(files["wav_path"]).write_bytes(b"")
            with check.assertRaisesRegex(FileNotFoundError, "gold_dp 的 WAV"):
                exec(package, scope)
            scope["MY_BPM"] = 100
            with check.assertRaisesRegex(RuntimeError, "設定已變更"):
                exec(package, scope)
        finally:
            os.chdir(cwd)
    print("[PASS] test_notebook_track_a_submission_guards")


if __name__ == "__main__":
    test_reward_versions_parity_and_stages()
    test_lab_utils_and_presets()
    test_llm_io_trace()
    test_stage_examples_and_notebook()
    test_notebook_track_a_submission_guards()
    print("\nALL LAB MODULE & NOTEBOOK TESTS PASSED!")
