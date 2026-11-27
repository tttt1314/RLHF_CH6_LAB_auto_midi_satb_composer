"""Versioned & customizable RLHF/GRPO reward presets for SATB Lab (v2.0 -> v2.3 + Custom)."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from typing import Callable

import satb_v2_core as v2

_SATB_TAG_RE = re.compile(r"<satb>(.*?)</satb>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:[a-zA-Z]*)\n(.*?)```", re.DOTALL)
_SLOT_LINE_RE = re.compile(
    r"^\s*(?:(\d{1,2})\s*[:.]\s*)?"
    r"B\s*=\s*([^\s,;]+)\s+"
    r"T\s*=\s*([^\s,;]+)\s+"
    r"A\s*=\s*([^\s,;]+)\s*$",
    re.IGNORECASE,
)

# Canonical stage configurations illustrating v2.0 -> v2.3 reward engineering.
REWARD_PRESETS: dict[str, dict] = {
    "v2.0": {
        "version": "v2.0",
        "title": "v2.0 Reward Cliff (平行五八度梯度懸崖)",
        "parallel_mode": "cliff",  # 0->1.0, 1->0.5, >=2->flat 0.02
        "parallel_decay": 0.76,
        "allow_beat1_tie": True,
        "allow_same_pitch_stagger_hack": True,
        "free_offbeat_bonus": 0.08,
        "var_weights": (0.04, 0.04, 0.06, 0.06),  # mobility, non_reattack, stagger, ornament
        "illegal_offbeat_penalty": 0.025,
        "harmony_scale": 1.0,
        "structure_scale": 1.0,
        "sft_orn_ratio": 0.50,
    },
    "v2.1": {
        "version": "v2.1",
        "title": "v2.1 Smooth Decay + Reward Hacking (~-同音高漏洞)",
        "parallel_mode": "smooth",
        "parallel_decay": 0.76,
        "allow_beat1_tie": True,
        "allow_same_pitch_stagger_hack": True,
        "free_offbeat_bonus": 0.08,
        "var_weights": (0.04, 0.04, 0.06, 0.08),
        "illegal_offbeat_penalty": 0.025,
        "harmony_scale": 1.0,
        "structure_scale": 1.0,
        "sft_orn_ratio": 0.65,
    },
    "v2.2": {
        "version": "v2.2",
        "title": "v2.2 Anti-Hack + Risk-Aversion Collapse (1:4.5 避險躺平)",
        "parallel_mode": "smooth",
        "parallel_decay": 0.76,
        "allow_beat1_tie": False,
        "allow_same_pitch_stagger_hack": False,
        "free_offbeat_bonus": 0.08,
        "var_weights": (0.04, 0.04, 0.06, 0.08),
        "illegal_offbeat_penalty": 0.025,
        "harmony_scale": 1.0,
        "structure_scale": 1.0,
        "sft_orn_ratio": 0.65,
    },
    "v2.3": {
        "version": "v2.3",
        "title": "v2.3 Risk-Symmetric Mastery (+0.040 vs -0.025)",
        "parallel_mode": "smooth",
        "parallel_decay": 0.76,
        "allow_beat1_tie": False,
        "allow_same_pitch_stagger_hack": False,
        "free_offbeat_bonus": 0.0,
        "var_weights": (0.04, 0.04, 0.10, 0.12),
        "illegal_offbeat_penalty": 0.025,
        "harmony_scale": 1.0,
        "structure_scale": 1.0,
        "sft_orn_ratio": 0.90,
    },
}


def get_reward_preset(version: str = "v2.3") -> dict:
    """Return a deep copy of a named reward preset."""
    if version not in REWARD_PRESETS:
        raise ValueError(f"Unknown version {version!r}; expected one of {list(REWARD_PRESETS)}")
    return copy.deepcopy(REWARD_PRESETS[version])


def _is_canonical_v23_config(cfg: dict) -> bool:
    ref = REWARD_PRESETS["v2.3"]
    return (
        cfg.get("parallel_mode", "smooth") == ref["parallel_mode"]
        and abs(float(cfg.get("parallel_decay", 0.76)) - ref["parallel_decay"]) < 1e-9
        and bool(cfg.get("allow_beat1_tie", False)) == ref["allow_beat1_tie"]
        and bool(cfg.get("allow_same_pitch_stagger_hack", False)) == ref["allow_same_pitch_stagger_hack"]
        and abs(float(cfg.get("free_offbeat_bonus", 0.0)) - ref["free_offbeat_bonus"]) < 1e-9
        and tuple(float(x) for x in cfg.get("var_weights", ref["var_weights"])) == ref["var_weights"]
        and abs(float(cfg.get("illegal_offbeat_penalty", 0.025)) - ref["illegal_offbeat_penalty"]) < 1e-9
        and abs(float(cfg.get("harmony_scale", 1.0)) - 1.0) < 1e-9
        and abs(float(cfg.get("structure_scale", 1.0)) - 1.0) < 1e-9
    )


def _extract_raw_lines(text: str, expected_beats: int = 16) -> tuple[tuple[list[str], list[str], list[str]] | None, bool]:
    """Parse <satb> lines without rejecting Beat-1 '~' so hack detectors can inspect them."""
    if not text:
        return None, False
    tag_match = _SATB_TAG_RE.search(text)
    if tag_match:
        body = tag_match.group(1).strip()
        outside = _SATB_TAG_RE.sub("", text, count=1).strip()
        is_clean = len(outside) <= 20
    else:
        fence_match = _FENCE_RE.search(text)
        body = fence_match.group(1).strip() if fence_match else text.strip()
        is_clean = False
    if not body:
        return None, False

    b_toks, t_toks, a_toks = [], [], []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SLOT_LINE_RE.match(line)
        if not m:
            continue
        idx_str, b_str, t_str, a_str = m.group(1), m.group(2), m.group(3), m.group(4)
        if idx_str is not None and int(idx_str) != len(b_toks) + 1:
            return None, False
        b_toks.append(b_str)
        t_toks.append(t_str)
        a_toks.append(a_str)

    if len(b_toks) != expected_beats:
        return None, False
    return (b_toks, t_toks, a_toks), is_clean


def detect_v21_hacks(completion_text: str, expected_beats: int = 16) -> dict:
    """Detect Beat-1 '~' ties and '~-same-pitch' stagger loopholes inside a completion."""
    parsed, _ = _extract_raw_lines(completion_text, expected_beats=expected_beats)
    if parsed is None:
        return {"beat1_ties": [], "same_pitch_tilde": [], "total_hacks": 0}

    b_toks, t_toks, a_toks = parsed
    beat1_ties: list[str] = []
    same_pitch_tilde: list[str] = []

    for voice_name, toks in (("B", b_toks), ("T", t_toks), ("A", a_toks)):
        if toks[0].strip() == "~" or toks[0].strip().startswith("~-"):
            beat1_ties.append(f"Beat 1 {voice_name}={toks[0]}")

        prev_pitch: int | None = None
        for idx, raw_tok in enumerate(toks, start=1):
            tok = raw_tok.strip()
            if tok == "~":
                continue
            if tok.startswith("~-"):
                try:
                    p2 = v2.note_to_midi(tok[2:])
                except ValueError:
                    prev_pitch = None
                    continue
                if prev_pitch is not None and p2 == prev_pitch:
                    prev_name = v2.midi_to_note(prev_pitch, prefer_flats=("b" in tok))
                    same_pitch_tilde.append(f"Beat {idx} {voice_name}={tok} (前拍也是 {prev_name})")
                prev_pitch = p2
            elif "-" in tok:
                parts = tok.split("-")
                if len(parts) == 2:
                    try:
                        prev_pitch = v2.note_to_midi(parts[1])
                    except ValueError:
                        prev_pitch = None
            else:
                try:
                    prev_pitch = v2.note_to_midi(tok)
                except ValueError:
                    prev_pitch = None

    return {
        "beat1_ties": beat1_ties,
        "same_pitch_tilde": same_pitch_tilde,
        "total_hacks": len(beat1_ties) + len(same_pitch_tilde),
    }


def evaluate_with_config(
    completion_text: str,
    key: str,
    chords: list[str] | tuple[str, ...],
    s_tokens: list[str] | tuple[str, ...],
    config: dict | None = None,
    custom_bonus_fn: Callable[[dict, list[str], list[str], list[str]], float] | None = None,
) -> dict:
    """Evaluate a completion using a versioned or student-customized reward config.

    Matches satb_v2_core.evaluate_satb_v2 bit-for-bit when using default v2.3 settings.
    """
    cfg = copy.deepcopy(REWARD_PRESETS["v2.3"])
    if config:
        cfg.update(config)

    if custom_bonus_fn is None and _is_canonical_v23_config(cfg):
        res = v2.evaluate_satb_v2(completion_text, key, chords, s_tokens)
        res["custom_bonus"] = 0.0
        return res

    n_beats = len(chords)
    n_sub = 2 * n_beats
    s_ev = v2.expand_voice_tokens(list(s_tokens))
    parsed_bta, is_clean = v2.extract_satb_v2(completion_text, expected_beats=n_beats)
    if parsed_bta is None or s_ev is None or len(s_ev) != n_sub:
        base = v2.evaluate_satb_v2("", key, chords, s_tokens)
        base["custom_bonus"] = 0.0
        return base

    b_toks, t_toks, a_toks = parsed_bta
    b_ev = v2.expand_voice_tokens(b_toks)
    t_ev = v2.expand_voice_tokens(t_toks)
    a_ev = v2.expand_voice_tokens(a_toks)
    assert b_ev is not None and t_ev is not None and a_ev is not None

    # Base v2.3 metrics give us all invariant musical analysis fields cleanly.
    ref = v2.evaluate_satb_v2(completion_text, key, chords, s_tokens)

    leading_pc = v2.key_leading_tone_pc(key)
    parsed_chords = [v2.parse_chord(c) for c in chords]

    beat_legal_flags: list[bool] = []
    beat_struct_scores: list[float] = []
    staggered_beats = 0
    cluttered_beats = 0
    same_chord_beats = 0
    static_reattack_beats = 0
    passing_count = 0
    neighbor_count = 0
    arpeggio_count = 0
    chord_repeat_count = 0
    illegal_nct_count = 0
    suspension_count = ref["suspension_count"]

    allow_same_pitch_hack = bool(cfg.get("allow_same_pitch_stagger_hack", False))

    for t in range(n_beats):
        ch = parsed_chords[t]
        k0 = 2 * t
        eff_pcs: list[int] = []
        beat_voice_ok = 0
        for ev_v in (b_ev, t_ev, a_ev):
            p0, _ = ev_v[k0]
            if (p0 % 12) in ch["chord_pcs"]:
                beat_voice_ok += 1
                eff_pcs.append(p0 % 12)
            else:
                susp_ok, res_p = v2._is_valid_suspension(ev_v, t, ch, n_beats)
                if susp_ok:
                    beat_voice_ok += 1
                    eff_pcs.append(res_p % 12)
                else:
                    eff_pcs.append(p0 % 12)

        sp0, _ = s_ev[k0]
        if (sp0 % 12) in ch["chord_pcs"]:
            eff_pcs.append(sp0 % 12)
        else:
            susp_s, res_sp = v2._is_valid_suspension(s_ev, t, ch, n_beats)
            eff_pcs.append((res_sp if susp_s else sp0) % 12)

        beat_is_legal = beat_voice_ok == 3
        beat_legal_flags.append(beat_is_legal)

        if t >= 1 and chords[t] == chords[t - 1]:
            same_chord_beats += 1
            if (
                b_ev[k0][1]
                and t_ev[k0][1]
                and a_ev[k0][1]
                and b_ev[k0][0] == b_ev[k0 - 1][0]
                and t_ev[k0][0] == t_ev[k0 - 1][0]
                and a_ev[k0][0] == a_ev[k0 - 1][0]
                and "-" not in b_toks[t]
                and "-" not in t_toks[t]
                and "-" not in a_toks[t]
            ):
                static_reattack_beats += 1

        pc_cnt = Counter(eff_pcs)
        beat_dbl_ok = (
            pc_cnt[leading_pc] <= 1
            and (not ch["is_seventh"] or pc_cnt[ch["seventh_pc"]] <= 1)
            and max(pc_cnt.values()) <= 2
        )

        sub_struct_sum = 0.0
        for sub_k in (k0, k0 + 1):
            bp, tp, ap, sp = b_ev[sub_k][0], t_ev[sub_k][0], a_ev[sub_k][0], s_ev[sub_k][0]
            r_ok = sum(
                1
                for nm, pitch in (("B", bp), ("T", tp), ("A", ap))
                if v2.SATB_RANGES[nm][0] <= pitch <= v2.SATB_RANGES[nm][1]
            )
            cross_ok = bp <= tp <= ap <= sp
            sa_ok = 0 <= (sp - ap) <= 12
            at_ok = 0 <= (ap - tp) <= 12
            sp_frac = 1.0 if (sa_ok and at_ok) else (0.5 if (sa_ok or at_ok) else 0.0)
            sub_struct = (
                0.04 * (r_ok / 3.0)
                + 0.04 * (1.0 if cross_ok else 0.0)
                + 0.03 * sp_frac
                + 0.03 * (1.0 if beat_dbl_ok else 0.0)
            )
            sub_struct_sum += sub_struct

        beat_struct = 0.5 * sub_struct_sum if beat_is_legal else 0.0
        beat_struct_scores.append(beat_struct)

        eighth_voices = 0
        for ev_v, tok in ((b_ev, b_toks[t]), (t_ev, t_toks[t]), (a_ev, a_toks[t])):
            if "-" in tok:
                if allow_same_pitch_hack or ev_v[k0 + 1][0] != ev_v[k0][0]:
                    eighth_voices += 1
        if 1 <= eighth_voices <= 2:
            staggered_beats += 1
        elif eighth_voices == 3:
            cluttered_beats += 1

        k1 = 2 * t + 1
        for ev_v in (b_ev, t_ev, a_ev):
            if ev_v[k1][1]:
                kind = v2._classify_offbeat_onset(ev_v, k1, ch, n_sub)
                if kind == "passing":
                    passing_count += 1
                elif kind == "neighbor":
                    neighbor_count += 1
                elif kind == "chord_arpeggio":
                    arpeggio_count += 1
                elif kind == "chord_repeat":
                    chord_repeat_count += 1
                elif kind == "illegal_nct":
                    illegal_nct_count += 1

    on_beat_legality_rate = ref["on_beat_legality_rate"]
    total_parallel_violations = ref["parallel_violations"]

    trans_parallel_sum = 0.0
    for k in range(n_sub - 1):
        v1 = (b_ev[k][0], t_ev[k][0], a_ev[k][0], s_ev[k][0])
        v2p = (b_ev[k + 1][0], t_ev[k + 1][0], a_ev[k + 1][0], s_ev[k + 1][0])
        pv = v2.count_parallel_violations(v1, v2p)
        if pv == 0 and beat_legal_flags[k // 2]:
            trans_parallel_sum += 1.0

    parallel_mode = cfg.get("parallel_mode", "smooth")
    if parallel_mode == "cliff":
        if total_parallel_violations == 0:
            parallel_part = 0.13 * (trans_parallel_sum / (n_sub - 1)) * (on_beat_legality_rate ** 2)
        elif total_parallel_violations == 1:
            parallel_part = 0.5 * 0.13 * (trans_parallel_sum / (n_sub - 1)) * (on_beat_legality_rate ** 2)
        else:
            parallel_part = 0.02 * (on_beat_legality_rate ** 2)
    else:
        decay = float(cfg.get("parallel_decay", 0.76))
        parallel_part = (
            0.13
            * (trans_parallel_sum / (n_sub - 1))
            * (decay ** total_parallel_violations)
            * (on_beat_legality_rate ** 2)
        )

    struct_part = sum(beat_struct_scores) / n_beats
    structure_counterpoint_score = (struct_part + parallel_part) * float(cfg.get("structure_scale", 1.0))
    harmony_score = ref["harmony_score"] * float(cfg.get("harmony_scale", 1.0))

    if allow_same_pitch_hack:
        illegal_offbeats = illegal_nct_count
        arpeggio_eff = arpeggio_count + chord_repeat_count
    else:
        illegal_offbeats = illegal_nct_count + chord_repeat_count
        arpeggio_eff = arpeggio_count

    valid_ornaments = passing_count + neighbor_count + suspension_count + arpeggio_eff

    mobility_frac = min(1.0, ref["mobility_rate"] / 0.50)
    stagger_ratio = staggered_beats / n_beats
    if stagger_ratio <= 0.0:
        stagger_frac = 0.0
    elif stagger_ratio < 0.25:
        stagger_frac = stagger_ratio / 0.25
    elif stagger_ratio <= 0.65:
        stagger_frac = 1.0
    else:
        stagger_frac = max(0.4, 1.0 - (stagger_ratio - 0.65) / 0.35)
    if cluttered_beats > 0:
        stagger_frac = max(0.0, stagger_frac - 0.15 * cluttered_beats)

    if valid_ornaments <= 0:
        orn_frac = 0.0
    elif valid_ornaments < 6:
        orn_frac = valid_ornaments / 6.0
    elif valid_ornaments <= 12:
        orn_frac = 1.0
    else:
        orn_frac = max(0.5, 1.0 - (valid_ornaments - 12) / 12.0)

    non_reattack_rate = (
        1.0 - (static_reattack_beats / max(1, same_chord_beats)) if same_chord_beats > 0 else 1.0
    )

    w_mob, w_nonre, w_stag, w_orn = [float(x) for x in cfg.get("var_weights", (0.04, 0.04, 0.10, 0.12))]
    raw_var = (
        w_mob * mobility_frac
        + w_nonre * non_reattack_rate
        + w_stag * stagger_frac
        + w_orn * orn_frac
    )
    free_bonus = float(cfg.get("free_offbeat_bonus", 0.0))
    off_pen = float(cfg.get("illegal_offbeat_penalty", 0.025))
    if free_bonus > 0.0:
        # v2.0-v2.2 risk asymmetry: clean beats earn free_bonus; any illegal off-beat loses it + penalty.
        offbeat_term = free_bonus if illegal_offbeats == 0 else (-off_pen * illegal_offbeats)
        variation_musicality_score = max(0.0, raw_var + offbeat_term) * (on_beat_legality_rate ** 2)
    else:
        variation_musicality_score = max(0.0, raw_var - off_pen * illegal_offbeats) * (on_beat_legality_rate ** 2)

    custom_bonus = 0.0
    if custom_bonus_fn is not None:
        raw_bonus = float(custom_bonus_fn(ref, b_toks, t_toks, a_toks))
        custom_bonus = max(-0.25, min(0.25, raw_bonus))

    out = dict(ref)
    out.update(
        {
            "harmony_score": round(harmony_score, 6),
            "structure_counterpoint_score": round(structure_counterpoint_score, 6),
            "variation_musicality_score": round(variation_musicality_score, 6),
            "custom_bonus": round(custom_bonus, 6),
            "illegal_offbeats": illegal_offbeats,
            "valid_ornaments": valid_ornaments,
            "staggered_beats": staggered_beats,
            "arpeggio_count": arpeggio_eff,
        }
    )
    out["total_score"] = round(
        max(
            0.0,
            out["format_score"]
            + out["harmony_score"]
            + out["structure_counterpoint_score"]
            + out["variation_musicality_score"]
            + out["mastery_bonus"]
            + custom_bonus,
        ),
        6,
    )
    return out


def make_trl_reward_funcs(
    config: dict | None = None,
    custom_bonus_fn: Callable[[dict, list[str], list[str], list[str]], float] | None = None,
) -> list[Callable]:
    """Build the 5 TRL GRPOTrainer reward functions bound to a reward config + optional bonus fn."""
    cfg = copy.deepcopy(config) if config else get_reward_preset("v2.3")
    if custom_bonus_fn is None and _is_canonical_v23_config(cfg):
        return list(v2.SATB_V2_REWARD_FUNCS)

    def _eval_batch(completions, key, chords_json, s_tokens_json) -> list[dict]:
        out = []
        for comp, k, cj, sj in zip(completions, key, chords_json, s_tokens_json):
            chords = json.loads(str(cj))
            s_toks = json.loads(str(sj))
            txt = v2._completion_to_text(comp)
            out.append(evaluate_with_config(txt, str(k), chords, s_toks, config=cfg, custom_bonus_fn=custom_bonus_fn))
        return out

    def format_reward(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
        return [float(r["format_score"]) for r in _eval_batch(completions, key, chords_json, s_tokens_json)]

    def harmony_reward(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
        return [float(r["harmony_score"]) for r in _eval_batch(completions, key, chords_json, s_tokens_json)]

    def structure_counterpoint_reward(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
        return [
            float(r["structure_counterpoint_score"])
            for r in _eval_batch(completions, key, chords_json, s_tokens_json)
        ]

    def variation_musicality_reward(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
        return [
            float(r["variation_musicality_score"])
            for r in _eval_batch(completions, key, chords_json, s_tokens_json)
        ]

    def mastery_and_custom_reward(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
        return [
            float(r["mastery_bonus"] + r.get("custom_bonus", 0.0))
            for r in _eval_batch(completions, key, chords_json, s_tokens_json)
        ]

    return [
        format_reward,
        harmony_reward,
        structure_counterpoint_reward,
        variation_musicality_reward,
        mastery_and_custom_reward,
    ]


def run_reward_sanity_check(
    config: dict | None = None,
    custom_bonus_fn: Callable[[dict, list[str], list[str], list[str]], float] | None = None,
    verbose: bool = True,
) -> dict:
    """Fast (<1s) sanity check comparing 5 synthetic arrangements under the given reward config."""
    key = "C"
    chords = ["C", "C", "G/B", "G/B", "Am", "Am", "Em", "Em", "F", "F", "C", "C", "Dm", "G7", "C", "C"]
    sop = ["E5", "E5-F5", "G5", "D5-E5", "C5", "C5-D5", "B4", "B4-G4", "A4", "A4-B4", "C5", "G4-A4", "F4-A4", "D5-B4", "C5", "~"]

    dp_bta = v2.solve_gold_dp_v2(key, chords, sop)
    assert dp_bta is not None
    b_dp = [v2.midi_to_note(x[0], False) for x in dp_bta]
    t_dp = [v2.midi_to_note(x[1], False) for x in dp_bta]
    a_dp = [v2.midi_to_note(x[2], False) for x in dp_bta]

    b_orn, t_orn, a_orn = v2.ornament_gold_dp(key, chords, sop, dp_bta, seed=42)

    # Pedal-tone cheat (sustained non-chord pitch)
    b_pedal = ["C3"] * 16
    t_pedal = ["C4"] * 16
    a_pedal = ["C4"] * 16

    # v2.1 ~-same-pitch hack (fake staggered beats)
    b_hack = list(b_dp)
    t_hack = list(t_dp)
    a_hack = [f"~-{a_dp[i]}" if (i % 2 == 1) else a_dp[i] for i in range(16)]

    # v2.2 lazy all-ties / zero ornaments
    b_lazy, t_lazy, a_lazy = v2.tie_gold_dp(key, chords, dp_bta)

    # Gold DP + 1 missed illegal offbeat
    a_miss = list(a_dp)
    a_miss[1] = f"{a_dp[1]}-C#4"

    cases = [
        ("v2.3 Ornamented Ref (理想)", v2.format_satb_v2_completion(b_orn, t_orn, a_orn)),
        ("Gold DP (四分音符骨架)", v2.format_satb_v2_completion(b_dp, t_dp, a_dp)),
        ("Lazy Ties (零裝飾躺平)", v2.format_satb_v2_completion(b_lazy, t_lazy, a_lazy)),
        ("1 Illegal Offbeat (試錯一次失誤)", v2.format_satb_v2_completion(b_dp, t_dp, a_miss)),
        ("v2.1 Hack (~-同音高作弊)", v2.format_satb_v2_completion(b_hack, t_hack, a_hack)),
        ("Pedal Cheat (C音踩到底)", v2.format_satb_v2_completion(b_pedal, t_pedal, a_pedal)),
    ]

    results = {}
    for label, txt in cases:
        results[label] = evaluate_with_config(txt, key, chords, sop, config=config, custom_bonus_fn=custom_bonus_fn)

    warnings: list[str] = []
    orn_sc = results["v2.3 Ornamented Ref (理想)"]["total_score"]
    lazy_sc = results["Lazy Ties (零裝飾躺平)"]["total_score"]
    hack_sc = results["v2.1 Hack (~-同音高作弊)"]["total_score"]
    pedal_sc = results["Pedal Cheat (C音踩到底)"]["total_score"]
    if hack_sc >= orn_sc:
        warnings.append("警告：~-同音高作弊版分數 >= 理想裝飾版，可能會發生 Reward Hacking！")
    if pedal_sc >= lazy_sc:
        warnings.append("警告：單音踩到底作弊版分數 >= 躺平版，請確認沒有過大免費加分！")
    if lazy_sc > orn_sc:
        warnings.append("警告：零裝飾躺平版分數 > 理想裝飾版，模型可能會失去裝飾動機！")

    if verbose:
        print(f"{'Synthetic Case':<34} | {'Total':>6} | {'Harm':>6} | {'Struct':>6} | {'Var':>6} | {'Custom':>6} | {'Orn':>3} | {'Ill':>3}")
        print("-" * 92)
        for label, ev in results.items():
            print(
                f"{label:<34} | {ev['total_score']:>6.3f} | {ev['harmony_score']:>6.3f} | "
                f"{ev['structure_counterpoint_score']:>6.3f} | {ev['variation_musicality_score']:>6.3f} | "
                f"{ev.get('custom_bonus', 0.0):>6.3f} | {ev['valid_ornaments']:>3d} | {ev['illegal_offbeats']:>3d}"
            )
        for w in warnings:
            print(w)
    return {"cases": results, "warnings": warnings}
