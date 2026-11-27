#!/usr/bin/env python3
"""Local tests and A/B preview MIDI generator (Gold DP vs. v2 Ornamented SATB)."""

import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import satb_v2_core as v2


def _verify_midi_file(path: str):
    assert os.path.exists(path) and os.path.getsize(path) > 0, f"Missing MIDI: {path}"
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"MThd"
    hdr_len, fmt, n_tracks, tpqn = struct.unpack(">IHHH", data[4:14])
    assert hdr_len == 6 and fmt == 1 and n_tracks == 4 and tpqn == 480
    assert data.count(b"MTrk") == 4
    return len(data)


def test_v2_scoring_and_ab_demos():
    preview_dir = os.path.join(HERE, "preview_demos")
    os.makedirs(preview_dir, exist_ok=True)

    pairs = [
        ("pair1_C", "C", 101),
        ("pair2_Am", "Am", 207),
    ]

    for idx, (prefix, key, seed) in enumerate(pairs, start=1):
        chords, s_tokens, dp_bta = v2.generate_rhythmic_problem(key=key, seed=seed)
        prefer_flats = key in v2.KEY_PREFER_FLATS

        # 1. Pure Gold DP quarter-note baseline
        b_dp = [v2.midi_to_note(x[0], prefer_flats) for x in dp_bta]
        t_dp = [v2.midi_to_note(x[1], prefer_flats) for x in dp_bta]
        a_dp = [v2.midi_to_note(x[2], prefer_flats) for x in dp_bta]
        dp_text = v2.format_satb_v2_completion(b_dp, t_dp, a_dp)
        ev_dp = v2.evaluate_satb_v2(dp_text, key, chords, s_tokens)

        assert 0.66 <= ev_dp["total_score"] <= 0.72, f"Gold DP out of expected v2.3 ~0.69 range: {ev_dp}"
        assert ev_dp["parallel_violations"] == 0
        assert ev_dp["static_reattack_beats"] > 0, f"Expected untied DP static_reattack_beats > 0: {ev_dp}"
        assert ev_dp["mastery_bonus"] == 0.0

        # 1b. Tied Gold DP (#3) strictly beats untied Gold DP and eliminates static re-attacks
        b_tied, t_tied, a_tied = v2.tie_gold_dp(key, chords, dp_bta)
        ev_tied = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_tied, t_tied, a_tied), key, chords, s_tokens)
        assert 0.71 <= ev_tied["total_score"] <= 0.75, f"Tied Gold DP out of v2.3 ~0.73 range: {ev_tied}"
        assert ev_tied["static_reattack_beats"] == 0, f"Tied Gold DP still has re-attacks: {ev_tied}"
        assert ev_tied["total_score"] > ev_dp["total_score"], (
            f"Expected tied DP ({ev_tied['total_score']}) > untied DP ({ev_dp['total_score']})"
        )

        # 2. v1 Pedal-Tone Hack check (on first pair)
        if idx == 1:
            hack_b = b_dp
            hack_t = ["A3"] * len(chords)
            hack_a = ["C4"] * len(chords)
            hack_text = v2.format_satb_v2_completion(hack_b, hack_t, hack_a)
            ev_hack = v2.evaluate_satb_v2(hack_text, key, chords, s_tokens)
            assert ev_hack["total_score"] < 0.45, f"Pedal-tone hack scored too high: {ev_hack}"
            print(
                f"[PASS] Pedal-tone hack crushed: score={ev_hack['total_score']:.3f} "
                f"(on_beat_leg={ev_hack['on_beat_legality_rate']:.2f}, mobility={ev_hack['mobility_rate']:.2f})"
            )

        # 3. Ornamented v2 arrangement
        b_orn, t_orn, a_orn = v2.ornament_gold_dp(key, chords, s_tokens, dp_bta, seed=seed)
        orn_text = v2.format_satb_v2_completion(b_orn, t_orn, a_orn)
        ev_orn = v2.evaluate_satb_v2(orn_text, key, chords, s_tokens)

        assert ev_orn["total_score"] >= 0.95, f"{prefix} ornamented score too low: {ev_orn}"
        assert ev_orn["parallel_violations"] == 0
        assert ev_orn["illegal_offbeats"] == 0
        assert ev_orn["static_reattack_beats"] == 0
        assert ev_orn["valid_ornaments"] >= 4
        assert ev_orn["mastery_bonus"] == 0.05

        # 3b. Smooth parallel violation gradient check (no flat >=2 cliff!)
        if idx == 1:
            # Force Alto to double Bass an octave higher on 2 beats (fewer violations) vs 6 beats (more violations)
            b_few, t_few, a_few = list(b_tied), list(t_tied), list(a_tied)
            for bt in range(0, 4):
                p_b = v2.note_to_midi(b_dp[bt])
                a_few[bt] = v2.midi_to_note(p_b + 12, prefer_flats)
            b_many, t_many, a_many = list(b_tied), list(t_tied), list(a_tied)
            for bt in range(0, 10):
                p_b = v2.note_to_midi(b_dp[bt])
                a_many[bt] = v2.midi_to_note(p_b + 12, prefer_flats)
            ev_few = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_few, t_few, a_few), key, chords, s_tokens)
            ev_many = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_many, t_many, a_many), key, chords, s_tokens)
            assert 1 <= ev_few["parallel_violations"] < ev_many["parallel_violations"]
            assert ev_tied["structure_counterpoint_score"] > ev_few["structure_counterpoint_score"] > ev_many["structure_counterpoint_score"], (
                f"Expected strict parallel gradient: 0->{ev_tied['structure_counterpoint_score']:.4f}, "
                f"{ev_few['parallel_violations']}->{ev_few['structure_counterpoint_score']:.4f}, "
                f"{ev_many['parallel_violations']}->{ev_many['structure_counterpoint_score']:.4f}"
            )
            print(
                f"[PASS] Smooth parallel gradient: 0 viol={ev_tied['structure_counterpoint_score']:.3f} > "
                f"{ev_few['parallel_violations']} viol={ev_few['structure_counterpoint_score']:.3f} > "
                f"{ev_many['parallel_violations']} viol={ev_many['structure_counterpoint_score']:.3f}"
            )

        # 4. Illegal leaping off-beat NCT test (on first pair)
        if idx == 1:
            bad_b = list(b_orn)
            bad_t = list(t_orn)
            bad_a = list(a_orn)
            # Force a true leaping non-chord tone (>= 5 semitones away from beat 0 pitch)
            p0_t = dp_bta[0][1]
            c0_pcs = v2.parse_chord(chords[0])["chord_pcs"]
            bad_q = next(q for q in (p0_t + 6, p0_t - 6, p0_t + 5, p0_t - 5) if (q % 12) not in c0_pcs)
            bad_t[0] = f"{v2.midi_to_note(p0_t, prefer_flats)}-{v2.midi_to_note(bad_q, prefer_flats)}"
            bad_text = v2.format_satb_v2_completion(bad_b, bad_t, bad_a)
            ev_bad = v2.evaluate_satb_v2(bad_text, key, chords, s_tokens)
            assert ev_bad["illegal_offbeats"] >= 1
            assert ev_bad["variation_musicality_score"] < ev_orn["variation_musicality_score"]
            assert ev_bad["total_score"] < ev_orn["total_score"]
            assert ev_bad["mastery_bonus"] == 0.0
            print(
                f"[PASS] Illegal leaping NCT caught: illegal_offbeats={ev_bad['illegal_offbeats']}, "
                f"var={ev_bad['variation_musicality_score']:.3f} < {ev_orn['variation_musicality_score']:.3f}"
            )

            # 4b. Beat-1 '~' rejection test
            b_b1, t_b1, a_b1 = list(b_tied), list(t_tied), list(a_tied)
            a_b1[0] = f"~-{a_dp[0]}"
            ev_b1 = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_b1, t_b1, a_b1), key, chords, s_tokens)
            assert not ev_b1["format_ok"] and ev_b1["total_score"] == 0.0, f"Beat-1 tie not rejected: {ev_b1}"
            print("[PASS] Beat-1 ~ rejection verified (format_ok=False, total_score=0.0)")

            # 4c. '~-same-pitch' chord_repeat loophole rejection test
            tie_beats = [t for t in range(1, len(chords)) if a_tied[t] == "~"]
            if tie_beats:
                tb = tie_beats[0]
                a_fake = list(a_tied)
                a_fake[tb] = f"~-{a_dp[tb]}"
                ev_fake = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_tied, t_tied, a_fake), key, chords, s_tokens)
                assert ev_fake["illegal_offbeats"] >= 1, f"Same-pitch ~-note hack not caught: {ev_fake}"
                assert ev_fake["staggered_beats"] <= ev_tied["staggered_beats"], (
                    f"Same-pitch ~-note gained stagger: {ev_fake['staggered_beats']} > {ev_tied['staggered_beats']}"
                )
                assert ev_fake["total_score"] < ev_tied["total_score"], (
                    f"Same-pitch ~-note scored >= clean ~: {ev_fake['total_score']} vs {ev_tied['total_score']}"
                )
                print(
                    f"[PASS] Same-pitch ~-note hack crushed: illegal_offbeats={ev_fake['illegal_offbeats']}, "
                    f"score={ev_fake['total_score']:.3f} < clean_tie={ev_tied['total_score']:.3f}"
                )

            # 4d. Risk/Reward symmetry test: 1 valid ornament gain > 1 illegal miss loss
            ev_1good = None
            for bt in range(len(chords) - 1):
                if b_tied[bt] == "~":
                    continue
                p_b = dp_bta[bt][0]
                ch_bt = v2.parse_chord(chords[bt])
                for q in v2._pitches_for_pcs(ch_bt["chord_pcs"], v2.SATB_RANGES["B"][0], v2.SATB_RANGES["B"][1]):
                    if 3 <= abs(q - p_b) <= 7:
                        b_try = list(b_tied)
                        b_try[bt] = f"{v2.midi_to_note(p_b, prefer_flats)}-{v2.midi_to_note(q, prefer_flats)}"
                        ev_cand = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_try, t_tied, a_tied), key, chords, s_tokens)
                        if ev_cand["illegal_offbeats"] == 0 and ev_cand["parallel_violations"] == 0 and ev_cand["valid_ornaments"] == 1:
                            ev_1good = ev_cand
                            break
                if ev_1good is not None:
                    break
            assert ev_1good is not None, "Could not find 1-ornament test example"
            b_miss = list(b_tied)
            b_miss[0] = f"{b_dp[0]}-{b_dp[0]}"  # chord_repeat offbeat miss
            ev_1bad = v2.evaluate_satb_v2(v2.format_satb_v2_completion(b_miss, t_tied, a_tied), key, chords, s_tokens)
            gain_good = ev_1good["total_score"] - ev_tied["total_score"]
            loss_bad = max(0.0, ev_tied["total_score"] - ev_1bad["total_score"])
            assert gain_good > loss_bad, f"Asymmetric risk trap remains: gain={gain_good:.4f} <= loss={loss_bad:.4f}"
            print(f"[PASS] Risk/reward symmetry verified: +1 valid={gain_good:+.4f} > -1 miss={-loss_bad:+.4f}")

        # 5. Export A/B MIDI + ABC files
        dp_mid = os.path.join(preview_dir, f"{prefix}_gold_dp.mid")
        orn_mid = os.path.join(preview_dir, f"{prefix}_v2_ornamented.mid")
        dp_abc = os.path.join(preview_dir, f"{prefix}_gold_dp.abc")
        orn_abc = os.path.join(preview_dir, f"{prefix}_v2_ornamented.abc")

        v2.write_satb_v2_midi(dp_mid, s_tokens, b_dp, t_dp, a_dp, bpm=104)
        v2.write_satb_v2_midi(orn_mid, s_tokens, b_orn, t_orn, a_orn, bpm=104)
        with open(dp_abc, "w", encoding="utf-8") as f:
            f.write(v2.satb_v2_to_abc(key, chords, s_tokens, b_dp, t_dp, a_dp, title=f"{prefix} Gold DP"))
        with open(orn_abc, "w", encoding="utf-8") as f:
            f.write(v2.satb_v2_to_abc(key, chords, s_tokens, b_orn, t_orn, a_orn, title=f"{prefix} v2 Ornamented"))

        dp_sz = _verify_midi_file(dp_mid)
        orn_sz = _verify_midi_file(orn_mid)

        # Verify TRL reward funcs sum to exact total_score
        args = (
            [""],
            [[{"role": "assistant", "content": orn_text}]],
            [key],
            [json.dumps(chords)],
            [json.dumps(s_tokens)],
        )
        trl_sum = round(sum(fn(*args)[0] for fn in v2.SATB_V2_REWARD_FUNCS), 6)
        assert abs(trl_sum - ev_orn["total_score"]) < 1e-6

        print(f"\n=== {prefix} (Key: {key}) | MIDI sizes: DP={dp_sz}B, v2={orn_sz}B ===")
        print(f"Soprano melody: {' '.join(s_tokens)}")
        print(f"{'Metric':<28} | {'Gold DP':>10} | {'v2 Ornamented':>13}")
        print("-" * 58)
        for lbl, fld in [
            ("Format (0.10)", "format_score"),
            ("Harmony (0.28)", "harmony_score"),
            ("Structure+Counterpoint (0.27)", "structure_counterpoint_score"),
            ("Variation+Musicality (0.30)", "variation_musicality_score"),
            ("Mastery Bonus (0.05)", "mastery_bonus"),
            ("TOTAL SCORE (1.00)", "total_score"),
            ("Parallel 5/8 Violations", "parallel_violations"),
            ("Static Re-Attack Beats", "static_reattack_beats"),
            ("Ties (~)", "tie_count"),
            ("Illegal Off-beats", "illegal_offbeats"),
            ("Valid Ornaments", "valid_ornaments"),
            ("  - Passing Tones", "passing_count"),
            ("  - Neighbor Tones", "neighbor_count"),
            ("  - Suspensions", "suspension_count"),
            ("  - Chordal Arpeggios", "arpeggio_count"),
            ("Staggered Beats (/16)", "staggered_beats"),
        ]:
            dv = ev_dp[fld]
            ov = ev_orn[fld]
            if isinstance(dv, float):
                print(f"{lbl:<28} | {dv:>10.3f} | {ov:>13.3f}")
            else:
                print(f"{lbl:<28} | {dv:>10d} | {ov:>13d}")

    print("\nALL SATB V2 SCORING & DEMO TESTS PASSED!")


def test_v2_splits():
    sft_rows, grpo_rows, eval_rows = v2.build_satb_v2_splits(
        num_sft=30, num_grpo=30, num_eval=14, orn_ratio=0.90, seed=123
    )
    assert len(sft_rows) == 30 and len(grpo_rows) == 30 and len(eval_rows) == 14

    def sig(r):
        return (r["key"], r["chords_json"], r["s_tokens_json"])

    sft_sigs = {sig(r) for r in sft_rows}
    grpo_sigs = {sig(r) for r in grpo_rows}
    eval_sigs = {sig(r) for r in eval_rows}
    assert len(sft_sigs) == 30 and len(grpo_sigs) == 30 and len(eval_sigs) == 14
    assert sft_sigs.isdisjoint(grpo_sigs)
    assert sft_sigs.isdisjoint(eval_sigs)
    assert grpo_sigs.isdisjoint(eval_sigs)

    orn_count = 0
    total_slots = 0
    eighth_slots = 0
    for r in sft_rows:
        chords = json.loads(r["chords_json"])
        s_tokens = json.loads(r["s_tokens_json"])
        ev = v2.evaluate_satb_v2(r["completion"], r["key"], chords, s_tokens)
        assert ev["parallel_violations"] == 0 and ev["illegal_offbeats"] == 0
        assert ev["static_reattack_beats"] == 0, f"SFT row has static re-attacks: {ev}"
        assert ev["on_beat_legality_rate"] == 1.0 and ev["bass_match_rate"] == 1.0
        if ev["valid_ornaments"] > 0:
            orn_count += 1
        parsed_bta, _ = v2.extract_satb_v2(r["completion"], expected_beats=len(chords))
        for voice in parsed_bta:
            for tok in voice:
                total_slots += 1
                if "-" in tok:
                    eighth_slots += 1
    eighth_pct = 100.0 * eighth_slots / max(1, total_slots)
    assert orn_count >= 22, f"Expected ornamented SFT rows (~27), got {orn_count}"
    assert eighth_pct >= 14.0, f"Expected >= 14% eighth-note SFT tokens, got {eighth_pct:.1f}%"
    print(f"[PASS] test_v2_splits (30 SFT [{orn_count} ornamented, {eighth_pct:.1f}% eighth slots, 0 re-attacks], 30 GRPO, 14 Eval, 100% disjoint)")


if __name__ == "__main__":
    test_v2_scoring_and_ab_demos()
    test_v2_splits()
