#!/usr/bin/env python3
"""Build per-Part pre-rendered MIDI/ABC/WAV stage examples from ablation results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lab_utils as lu  # noqa: E402
import reward_versions as rv  # noqa: E402
import satb_v2_core as v2  # noqa: E402

STAGE_SPECS = [
    {
        "stage_id": "v2.0",
        "title": "Part 1 (v2.0): Reward Cliff 梯度懸崖",
        "lesson": "平行五八度 >= 2 次直接卡死在常數 0.02，GRPO 失去梯度方向 -> 和弦缺音 (comp=0.19)、幾乎無裝飾 (orn=0)。",
        "eval_path": "results/ablation/v2_0/post_grpo_eval.json",
        "idx": 2,
    },
    {
        "stage_id": "v2.1",
        "title": "Part 2 (v2.1): Reward Hacking (~-同音高漏洞)",
        "lesson": "平滑衰減救回分數，但模型學會用 ~-F4 / ~-D4 / ~-G4 重複前拍同音高假裝節奏錯開騙分！",
        "eval_path": "results/ablation/v2_1/post_grpo_eval.json",
        "idx": 0,
    },
    {
        "stage_id": "v2.2",
        "title": "Part 3 (v2.2): Risk-Aversion Collapse (避險躺平)",
        "lesson": "補死漏洞後因獎懲比達 1:4.5，模型寧可 0 裝飾 (orn=0) 並填滿 21 個延音 ~，零失誤但聽起來呆板。",
        "eval_path": "results/ablation/v2_2/post_grpo_v22_eval.json",
        "idx": 0,
    },
    {
        "stage_id": "v2.3",
        "title": "Part 4 (v2.3): Risk-Symmetric Mastery (風險對稱校正)",
        "lesson": "移除免費躺平分並設 +0.040 > -0.025 對稱獎懲 -> 平行違反=0、合法裝飾=7、錯開=6、總分=0.935！",
        "eval_path": "results/v2_3/post_grpo_eval.json",
        "idx": 28,
    },
]


def main() -> None:
    out_dir = REPO_ROOT / "demos" / "stage_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = lu.find_soundfont()
    print(f"Using soundfont: {sf}")

    manifest: dict[str, dict] = {}
    for spec in STAGE_SPECS:
        sid = spec["stage_id"]
        tag = sid.replace(".", "")
        eval_data = json.loads((REPO_ROOT / spec["eval_path"]).read_text(encoding="utf-8"))
        rec = eval_data["records"][spec["idx"]]
        key = rec["key"]
        chords = json.loads(rec["chords_json"])
        s_tokens = json.loads(rec["s_tokens_json"])
        completion = rec["completion"]
        bpm = 96

        parsed_grpo, _ = v2.extract_satb_v2(completion, expected_beats=len(chords))
        assert parsed_grpo is not None, f"Failed to parse {sid} idx={spec['idx']}"
        b_g, t_g, a_g = parsed_grpo

        dp_bta = v2.solve_gold_dp_v2(key, chords, s_tokens)
        assert dp_bta is not None, f"Gold DP failed on {sid} idx={spec['idx']}"
        prefer_flats = key in v2.KEY_PREFER_FLATS
        b_dp = [v2.midi_to_note(x[0], prefer_flats) for x in dp_bta]
        t_dp = [v2.midi_to_note(x[1], prefer_flats) for x in dp_bta]
        a_dp = [v2.midi_to_note(x[2], prefer_flats) for x in dp_bta]

        grpo_stem = f"stage_{tag}_grpo"
        dp_stem = f"stage_{tag}_gold_dp"

        v2.write_satb_v2_midi(str(out_dir / f"{grpo_stem}.mid"), s_tokens, b_g, t_g, a_g, bpm=bpm)
        (out_dir / f"{grpo_stem}.abc").write_text(
            v2.satb_v2_to_abc(key, chords, s_tokens, b_g, t_g, a_g, title=f"{sid} GRPO Example"),
            encoding="utf-8",
        )
        v2.write_satb_v2_midi(str(out_dir / f"{dp_stem}.mid"), s_tokens, b_dp, t_dp, a_dp, bpm=bpm)
        (out_dir / f"{dp_stem}.abc").write_text(
            v2.satb_v2_to_abc(key, chords, s_tokens, b_dp, t_dp, a_dp, title=f"{sid} Gold DP Baseline"),
            encoding="utf-8",
        )

        if sf is not None:
            for stem in (grpo_stem, dp_stem):
                ok, msg = lu.render_midi_to_wav(out_dir / f"{stem}.mid", out_dir / f"{stem}.wav", soundfont=sf)
                assert ok, msg

        ev_v23 = rv.evaluate_with_config(completion, key, chords, s_tokens, config=rv.REWARD_PRESETS["v2.3"])
        ev_dp = rv.evaluate_with_config(
            v2.format_satb_v2_completion(b_dp, t_dp, a_dp), key, chords, s_tokens, config=rv.REWARD_PRESETS["v2.3"]
        )
        hacks = rv.detect_v21_hacks(completion, expected_beats=len(chords))

        manifest[sid] = {
            "stage_id": sid,
            "title": spec["title"],
            "lesson": spec["lesson"],
            "key": key,
            "bpm": bpm,
            "chords": chords,
            "soprano": s_tokens,
            "grpo_mid": f"demos/stage_examples/{grpo_stem}.mid",
            "grpo_abc": f"demos/stage_examples/{grpo_stem}.abc",
            "grpo_wav": f"demos/stage_examples/{grpo_stem}.wav",
            "gold_dp_mid": f"demos/stage_examples/{dp_stem}.mid",
            "gold_dp_abc": f"demos/stage_examples/{dp_stem}.abc",
            "gold_dp_wav": f"demos/stage_examples/{dp_stem}.wav",
            "completion": completion,
            "orig_eval": {
                "total_score": rec["total_score"],
                "completeness_rate": rec["completeness_rate"],
                "parallel_violations": rec["parallel_violations"],
                "valid_ornaments": rec["valid_ornaments"],
                "staggered_beats": rec["staggered_beats"],
                "tie_count": rec["tie_count"],
                "illegal_offbeats": rec.get("illegal_offbeats", 0),
            },
            "v23_eval": {
                "total_score": ev_v23["total_score"],
                "completeness_rate": ev_v23["completeness_rate"],
                "parallel_violations": ev_v23["parallel_violations"],
                "valid_ornaments": ev_v23["valid_ornaments"],
                "staggered_beats": ev_v23["staggered_beats"],
                "tie_count": ev_v23["tie_count"],
                "illegal_offbeats": ev_v23["illegal_offbeats"],
            },
            "gold_dp_eval": {
                "total_score": ev_dp["total_score"],
                "completeness_rate": ev_dp["completeness_rate"],
                "parallel_violations": ev_dp["parallel_violations"],
                "valid_ornaments": ev_dp["valid_ornaments"],
                "staggered_beats": ev_dp["staggered_beats"],
            },
            "hacks_detected": hacks,
        }
        print(
            f"[OK] {sid}: key={key}, orig_score={rec['total_score']:.3f}, "
            f"v23_score={ev_v23['total_score']:.3f}, orn={rec['valid_ornaments']}, "
            f"hacks={hacks['total_hacks']}"
        )

    manifest_path = out_dir / "stage_examples.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
