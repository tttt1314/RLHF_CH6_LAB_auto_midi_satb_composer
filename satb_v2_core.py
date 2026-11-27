#!/usr/bin/env python3
"""v2 Rhythmic & Ornamented SATB Accompaniment Core Engine.

Supports 16-beat (4 bars of 4/4) melodies & chord progressions with eighth-note
subdivisions (`note1-note2`), tied sustains (`~`), and suspensions (`~-resolve`).
Gold DP serves as the ~0.79 harmonic baseline; GRPO rewards contrapuntal
variation, passing/neighbor tones, suspensions, and rhythmic staggering up to 1.00.
"""

from __future__ import annotations

from collections import Counter
import functools
import json
import os
import random
import re
import struct

# ---------------------------------------------------------------------------
# Pitch, Scale, Key Signature & Chord Utilities
# ---------------------------------------------------------------------------

LETTER_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PC_TO_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_TO_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

KEY_SIGNATURES: dict[str, dict[str, int]] = {
    "C": {},
    "G": {"F": 1},
    "D": {"F": 1, "C": 1},
    "F": {"B": -1},
    "Am": {},
    "Dm": {"B": -1},
    "Em": {"F": 1},
}

KEY_TONIC_PC: dict[str, int] = {
    "C": 0,
    "G": 7,
    "D": 2,
    "F": 5,
    "Am": 9,
    "Dm": 2,
    "Em": 4,
}

KEY_PREFER_FLATS: set[str] = {"F", "Dm"}

# Diatonic pitch classes (including harmonic/melodic leading tone in minor keys)
KEY_DIATONIC_PCS: dict[str, frozenset[int]] = {
    "C": frozenset({0, 2, 4, 5, 7, 9, 11}),
    "G": frozenset({7, 9, 11, 0, 2, 4, 6}),
    "D": frozenset({2, 4, 6, 7, 9, 11, 1}),
    "F": frozenset({5, 7, 9, 10, 0, 2, 4}),
    "Am": frozenset({9, 11, 0, 2, 4, 5, 7, 8}),
    "Dm": frozenset({2, 4, 5, 7, 9, 10, 0, 1}),
    "Em": frozenset({4, 6, 7, 9, 11, 0, 2, 3}),
}

SATB_RANGES: dict[str, tuple[int, int]] = {
    "B": (40, 60),  # E2 - C4
    "T": (48, 67),  # C3 - G4
    "A": (55, 74),  # G3 - D5
    "S": (60, 81),  # C4 - A5
}

CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "m": (0, 3, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "7": (0, 4, 7, 10),
    "m7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
}

KEYS = ["C", "G", "D", "F", "Am", "Dm", "Em"]

_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#b]{0,2})(-?\d)\s*$")
_CHORD_RE = re.compile(
    r"^\s*([A-G][#b]?)(maj7|m7|maj|min|dim|m|7|)?(?:/([A-G][#b]?))?\s*$"
)
_SATB_TAG_RE = re.compile(r"<satb>([\s\S]*?)</satb>", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:satb|txt|text)?\s*([\s\S]*?)```", re.IGNORECASE)
_V2_TOKEN_PAT = r"(?:~-[A-G][#b]{0,2}-?\d|~|[A-G][#b]{0,2}-?\d-[A-G][#b]{0,2}-?\d|[A-G][#b]{0,2}-?\d)"
_SLOT_LINE_RE = re.compile(
    rf"^\s*(?:(\d+)\s*:\s*)?"
    rf"B\s*=\s*({_V2_TOKEN_PAT})\s+"
    rf"T\s*=\s*({_V2_TOKEN_PAT})\s+"
    rf"A\s*=\s*({_V2_TOKEN_PAT})"
    rf"(?:\s+S\s*=\s*{_V2_TOKEN_PAT})?\s*$",
    re.IGNORECASE,
)


def _pc_from_name(pitch_class_name: str) -> int:
    s = pitch_class_name.strip()
    if not s or s[0].upper() not in LETTER_TO_PC:
        raise ValueError(f"Invalid pitch class: {pitch_class_name!r}")
    pc = LETTER_TO_PC[s[0].upper()]
    for ch in s[1:]:
        if ch == "#":
            pc += 1
        elif ch == "b":
            pc -= 1
        else:
            raise ValueError(f"Invalid accidental in pitch class: {pitch_class_name!r}")
    return pc % 12


def note_to_midi(name: str) -> int:
    m = _NOTE_RE.match(name)
    if not m:
        raise ValueError(f"Invalid scientific pitch note: {name!r}")
    letter = m.group(1).upper()
    acc = m.group(2)
    octave = int(m.group(3))
    pc = LETTER_TO_PC[letter] + acc.count("#") - acc.count("b")
    return (octave + 1) * 12 + pc


def midi_to_note(midi: int, prefer_flats: bool = False) -> str:
    pc = midi % 12
    octave = (midi // 12) - 1
    names = PC_TO_FLAT if prefer_flats else PC_TO_SHARP
    return f"{names[pc]}{octave}"


def midi_to_abc_pitch(midi: int, key: str = "C", prefer_flats: bool | None = None) -> str:
    if prefer_flats is None:
        prefer_flats = key in KEY_PREFER_FLATS
    pc = midi % 12
    octave = (midi // 12) - 1
    note_name = (PC_TO_FLAT if prefer_flats else PC_TO_SHARP)[pc]
    letter = note_name[0]
    acc_val = 1 if "#" in note_name else (-1 if "b" in note_name else 0)
    sig_val = KEY_SIGNATURES.get(key, {}).get(letter, 0)

    if acc_val == sig_val:
        prefix = ""
    elif acc_val == 0:
        prefix = "="
    elif acc_val == 1:
        prefix = "^"
    else:
        prefix = "_"

    if octave <= 4:
        base = letter.upper() + ("," * (4 - octave))
    else:
        base = letter.lower() + ("'" * (octave - 5))
    return f"{prefix}{base}"


def key_leading_tone_pc(key: str) -> int:
    if key not in KEY_TONIC_PC:
        raise ValueError(f"Unsupported key: {key!r}")
    return (KEY_TONIC_PC[key] + 11) % 12


@functools.lru_cache(maxsize=512)
def parse_chord(symbol: str) -> dict:
    m = _CHORD_RE.match(symbol)
    if not m:
        raise ValueError(f"Unsupported chord symbol: {symbol!r}")
    root_name, quality, bass_name = m.group(1), m.group(2) or "", m.group(3)
    root_pc = _pc_from_name(root_name)
    intervals = CHORD_INTERVALS[quality]
    pcs = tuple((root_pc + iv) % 12 for iv in intervals)
    third_pc = pcs[1]
    fifth_pc = pcs[2]
    seventh_pc = pcs[3] if len(pcs) == 4 else None
    required_bass_pc = _pc_from_name(bass_name) if bass_name else root_pc
    return {
        "symbol": symbol.strip(),
        "quality": quality,
        "root_pc": root_pc,
        "third_pc": third_pc,
        "fifth_pc": fifth_pc,
        "seventh_pc": seventh_pc,
        "chord_pcs": frozenset(pcs),
        "required_bass_pc": required_bass_pc,
        "is_seventh": seventh_pc is not None,
    }


# ---------------------------------------------------------------------------
# Sub-Beat Token Expander & Completion Extractor
# ---------------------------------------------------------------------------


def expand_voice_tokens(tokens: list[str]) -> list[tuple[int, bool]] | None:
    """Expand N beat tokens into 2*N eighth-note sub-beats of (midi_pitch, is_onset)."""
    events: list[tuple[int, bool]] = []
    for beat_idx, raw_tok in enumerate(tokens):
        tok = raw_tok.strip()
        if tok == "~":
            if beat_idx == 0 or not events:
                return None
            prev_p = events[-1][0]
            events.append((prev_p, False))
            events.append((prev_p, False))
        elif tok.startswith("~-"):
            if beat_idx == 0 or not events:
                return None
            try:
                p2 = note_to_midi(tok[2:])
            except ValueError:
                return None
            prev_p = events[-1][0]
            events.append((prev_p, False))
            events.append((p2, True))
        elif "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2:
                return None
            try:
                p1 = note_to_midi(parts[0])
                p2 = note_to_midi(parts[1])
            except ValueError:
                return None
            events.append((p1, True))
            events.append((p2, True))
        else:
            try:
                p = note_to_midi(tok)
            except ValueError:
                return None
            events.append((p, True))
            events.append((p, False))
    return events


def _completion_to_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
        return str(first)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def extract_satb_v2(
    text: str,
    expected_beats: int = 16,
) -> tuple[tuple[list[str], list[str], list[str]] | None, bool]:
    """Extract (B_tokens, T_tokens, A_tokens) of length expected_beats and clean-format flag."""
    if not text:
        return None, False

    is_clean = False
    tag_match = _SATB_TAG_RE.search(text)
    if tag_match:
        body = tag_match.group(1).strip()
        outside = _SATB_TAG_RE.sub("", text, count=1).strip()
        is_clean = len(outside) <= 20
    else:
        fence_match = _FENCE_RE.search(text)
        body = fence_match.group(1).strip() if fence_match else text.strip()

    if not body:
        return None, False

    b_toks: list[str] = []
    t_toks: list[str] = []
    a_toks: list[str] = []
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

    if (
        expand_voice_tokens(b_toks) is None
        or expand_voice_tokens(t_toks) is None
        or expand_voice_tokens(a_toks) is None
    ):
        return None, False

    return (b_toks, t_toks, a_toks), is_clean


# ---------------------------------------------------------------------------
# Contrapuntal & Harmonic Verification Engine (32 Sub-Beats)
# ---------------------------------------------------------------------------


def count_parallel_violations(
    v1: tuple[int, int, int, int],
    v2: tuple[int, int, int, int],
) -> int:
    """Count parallel 5ths and parallel 8ves/unisons across all 6 SATB pairs."""
    violations = 0
    for i in range(4):
        for j in range(i + 1, 4):
            m_i = v2[i] - v1[i]
            m_j = v2[j] - v1[j]
            if m_i * m_j <= 0:
                continue
            d1 = abs(v1[j] - v1[i]) % 12
            d2 = abs(v2[j] - v2[i]) % 12
            if (d1 == 7 and d2 == 7) or (d1 == 0 and d2 == 0):
                violations += 1
    return violations


def has_voice_overlap(
    v1: tuple[int, int, int, int],
    v2: tuple[int, int, int, int],
) -> bool:
    b1, t1, a1, s1 = v1
    b2, t2, a2, s2 = v2
    return b2 > t1 or t2 < b1 or t2 > a1 or a2 < t1 or a2 > s1 or s2 < a1


def _is_valid_suspension(
    ev: list[tuple[int, bool]],
    beat_idx: int,
    ch: dict,
    n_beats: int,
) -> tuple[bool, int]:
    """Check if a tied sub0 pitch resolves down 1-2 semitones to a chord tone.

    Returns (is_valid_suspension, resolution_pitch).
    """
    k0 = 2 * beat_idx
    p0, on0 = ev[k0]
    if on0:
        return False, p0

    k1 = k0 + 1
    p1, on1 = ev[k1]
    # Case A: ~-resolve within the same beat (sub1 resolves down 1-2 semitones)
    if on1 and -2 <= (p1 - p0) <= -1 and (p1 % 12) in ch["chord_pcs"]:
        return True, p1

    # Case B: full-beat ~ that resolves on beat_idx + 1 sub0
    if not on1 and p1 == p0 and beat_idx + 1 < n_beats:
        k_next = 2 * (beat_idx + 1)
        p_next, on_next = ev[k_next]
        if on_next and -2 <= (p_next - p0) <= -1 and (p_next % 12) in ch["chord_pcs"]:
            return True, p_next

    return False, p0


def _classify_offbeat_onset(
    ev: list[tuple[int, bool]],
    k: int,
    ch: dict,
    n_sub: int,
) -> str:
    """Classify a weak eighth-note onset at sub-beat k (k is odd).

    Returns one of: 'chord_arpeggio', 'chord_repeat', 'passing', 'neighbor', 'illegal_nct'.
    """
    p = ev[k][0]
    p_prev = ev[k - 1][0]
    if (p % 12) in ch["chord_pcs"]:
        if p == p_prev:
            return "chord_repeat"
        return "chord_arpeggio"

    # Non-chord tone on weak eighth note: must be stepwise passing or neighbor tone
    if k + 1 >= n_sub:
        return "illegal_nct"
    p_next = ev[k + 1][0]
    d1 = p - p_prev
    d2 = p_next - p

    # Passing tone: stepwise in the same direction
    if 1 <= abs(d1) <= 2 and 1 <= abs(d2) <= 2 and (d1 * d2) > 0:
        return "passing"

    # Neighbor tone: stepwise departure and return to original pitch
    if 1 <= abs(d1) <= 2 and p_next == p_prev:
        return "neighbor"

    return "illegal_nct"


def evaluate_satb_v2(
    raw_text: str,
    key: str,
    chords: list[str] | tuple[str, ...],
    s_tokens: list[str] | tuple[str, ...],
) -> dict:
    return evaluate_satb_v2_cached(
        raw_text,
        key,
        json.dumps(list(chords)),
        json.dumps(list(s_tokens)),
    )


@functools.lru_cache(maxsize=8192)
def evaluate_satb_v2_cached(
    raw_text: str,
    key: str,
    chords_json: str,
    s_tokens_json: str,
) -> dict:
    chords = json.loads(chords_json)
    s_tokens = json.loads(s_tokens_json)
    n_beats = len(chords)
    n_sub = 2 * n_beats

    parsed_bta, is_clean = extract_satb_v2(raw_text, expected_beats=n_beats)
    s_ev = expand_voice_tokens(list(s_tokens))
    if parsed_bta is None or s_ev is None or len(s_ev) != n_sub:
        return {
            "format_score": 0.0,
            "harmony_score": 0.0,
            "structure_counterpoint_score": 0.0,
            "variation_musicality_score": 0.0,
            "mastery_bonus": 0.0,
            "total_score": 0.0,
            "is_clean": False,
            "format_ok": False,
            "on_beat_legality_rate": 0.0,
            "bass_match_rate": 0.0,
            "completeness_rate": 0.0,
            "in_range_rate": 0.0,
            "no_crossing_rate": 0.0,
            "spacing_ok_rate": 0.0,
            "doubling_ok_rate": 0.0,
            "parallel_violations": 0,
            "illegal_offbeats": 0,
            "valid_ornaments": 0,
            "passing_count": 0,
            "neighbor_count": 0,
            "suspension_count": 0,
            "arpeggio_count": 0,
            "tie_count": 0,
            "staggered_beats": 0,
            "static_reattack_beats": 0,
            "mobility_rate": 0.0,
            "mastery": False,
        }

    b_toks, t_toks, a_toks = parsed_bta
    b_ev = expand_voice_tokens(b_toks)
    t_ev = expand_voice_tokens(t_toks)
    a_ev = expand_voice_tokens(a_toks)
    assert b_ev is not None and t_ev is not None and a_ev is not None

    format_score = 0.10 if is_clean else 0.05
    leading_pc = key_leading_tone_pc(key)
    parsed_chords = [parse_chord(c) for c in chords]

    # Per-beat analysis
    on_beat_legal_count = 0
    bass_hits = 0
    complete_hits = 0
    harmony_sum = 0.0

    beat_legal_flags: list[bool] = []
    beat_struct_scores: list[float] = []

    in_range_hits = 0
    no_crossing_hits = 0
    spacing_hits = 0
    doubling_hits = 0
    range_errors = 0
    crossing_errors = 0
    spacing_errors = 0
    doubling_errors = 0

    suspension_count = 0
    tie_count = 0
    staggered_beats = 0
    cluttered_beats = 0
    same_chord_beats = 0
    static_reattack_beats = 0

    for t in range(n_beats):
        ch = parsed_chords[t]
        k0 = 2 * t
        eff_pcs: list[int] = []

        # Check on-beat legality for B, T, A (chord tone or valid suspension)
        beat_voice_ok = 0
        for ev_v in (b_ev, t_ev, a_ev):
            p0, on0 = ev_v[k0]
            if (p0 % 12) in ch["chord_pcs"]:
                beat_voice_ok += 1
                eff_pcs.append(p0 % 12)
                if not on0:
                    tie_count += 1
            else:
                susp_ok, res_p = _is_valid_suspension(ev_v, t, ch, n_beats)
                if susp_ok:
                    beat_voice_ok += 1
                    suspension_count += 1
                    eff_pcs.append(res_p % 12)
                else:
                    eff_pcs.append(p0 % 12)

        # Soprano effective pc
        sp0, _ = s_ev[k0]
        if (sp0 % 12) in ch["chord_pcs"]:
            eff_pcs.append(sp0 % 12)
        else:
            susp_s, res_sp = _is_valid_suspension(s_ev, t, ch, n_beats)
            eff_pcs.append((res_sp if susp_s else sp0) % 12)

        on_beat_legal_count += beat_voice_ok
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

        bass_ok = (b_ev[k0][0] % 12) == ch["required_bass_pc"]
        if bass_ok:
            bass_hits += 1

        eff_set = set(eff_pcs)
        if ch["is_seventh"]:
            comp_ok = (
                ch["root_pc"] in eff_set
                and ch["third_pc"] in eff_set
                and ch["seventh_pc"] in eff_set
            )
            comp_frac = 1.0 if comp_ok else 0.0
            if comp_ok:
                complete_hits += 1
        else:
            has_r3 = ch["root_pc"] in eff_set and ch["third_pc"] in eff_set
            has_5 = ch["fifth_pc"] in eff_set
            if has_r3 and has_5:
                comp_frac = 1.0
                complete_hits += 1
            elif has_r3:
                comp_frac = 0.35
            else:
                comp_frac = 0.0

        harmony_sum += (
            0.11 * (beat_voice_ok / 3.0)
            + 0.08 * (1.0 if bass_ok else 0.0)
            + 0.09 * comp_frac
        )

        # Doubling check on beat head (using effective chord pcs; weak passing eighth notes exempt)
        pc_cnt = Counter(eff_pcs)
        beat_dbl_ok = (
            pc_cnt[leading_pc] <= 1
            and (not ch["is_seventh"] or pc_cnt[ch["seventh_pc"]] <= 1)
            and max(pc_cnt.values()) <= 2
        )

        # Check SATB structure on both sub-beats of beat t
        sub_struct_sum = 0.0
        for sub_k in (k0, k0 + 1):
            bp, tp, ap, sp = b_ev[sub_k][0], t_ev[sub_k][0], a_ev[sub_k][0], s_ev[sub_k][0]
            r_ok = sum(
                1
                for nm, pitch in (("B", bp), ("T", tp), ("A", ap))
                if SATB_RANGES[nm][0] <= pitch <= SATB_RANGES[nm][1]
            )
            in_range_hits += r_ok
            range_errors += 3 - r_ok

            cross_ok = bp <= tp <= ap <= sp
            if cross_ok:
                no_crossing_hits += 1
            else:
                crossing_errors += 1

            sa_ok = 0 <= (sp - ap) <= 12
            at_ok = 0 <= (ap - tp) <= 12
            if sa_ok and at_ok:
                sp_frac = 1.0
                spacing_hits += 1
            elif sa_ok or at_ok:
                sp_frac = 0.5
                spacing_errors += 1
            else:
                sp_frac = 0.0
                spacing_errors += 1

            if beat_dbl_ok:
                doubling_hits += 1
            else:
                doubling_errors += 1

            sub_struct = (
                0.04 * (r_ok / 3.0)
                + 0.04 * (1.0 if cross_ok else 0.0)
                + 0.03 * sp_frac
                + 0.03 * (1.0 if beat_dbl_ok else 0.0)
            )
            sub_struct_sum += sub_struct

        beat_struct = 0.5 * sub_struct_sum
        # Per-beat hard gate against pedal-tone non-chord cheating
        if not beat_is_legal:
            beat_struct = 0.0
        beat_struct_scores.append(beat_struct)

        # Rhythmic staggering count on beat t (1 or 2 accompaniment voices moving with distinct eighths)
        eighth_voices = 0
        for ev_v, tok in ((b_ev, b_toks[t]), (t_ev, t_toks[t]), (a_ev, a_toks[t])):
            if "-" in tok and ev_v[k0 + 1][0] != ev_v[k0][0]:
                eighth_voices += 1
        if 1 <= eighth_voices <= 2:
            staggered_beats += 1
        elif eighth_voices == 3:
            cluttered_beats += 1

    harmony_score = harmony_sum / n_beats
    struct_part = sum(beat_struct_scores) / n_beats  # max 0.14

    # Check all 31 sub-beat transitions for parallel 5ths/8ves
    on_beat_legality_rate = on_beat_legal_count / (3.0 * n_beats)
    total_parallel_violations = 0
    trans_parallel_sum = 0.0
    for k in range(n_sub - 1):
        v1 = (b_ev[k][0], t_ev[k][0], a_ev[k][0], s_ev[k][0])
        v2 = (b_ev[k + 1][0], t_ev[k + 1][0], a_ev[k + 1][0], s_ev[k + 1][0])
        pv = count_parallel_violations(v1, v2)
        total_parallel_violations += pv
        beat_t = k // 2
        p_ok = 1.0 if (pv == 0 and beat_legal_flags[beat_t]) else 0.0
        trans_parallel_sum += p_ok

    parallel_part = (
        0.13
        * (trans_parallel_sum / (n_sub - 1))
        * (0.76 ** total_parallel_violations)
        * (on_beat_legality_rate ** 2)
    )

    # Check off-beat legality (k odd: 1, 3, ..., 31) across B, T, A
    total_offbeat_onsets = 0
    illegal_offbeats = 0
    passing_count = 0
    neighbor_count = 0
    arpeggio_count = 0
    offbeat_legal_beats = 0

    for t in range(n_beats):
        ch = parsed_chords[t]
        k1 = 2 * t + 1
        beat_illegal = 0
        for ev_v in (b_ev, t_ev, a_ev):
            if ev_v[k1][1]:  # weak-eighth onset
                total_offbeat_onsets += 1
                kind = _classify_offbeat_onset(ev_v, k1, ch, n_sub)
                if kind == "passing":
                    passing_count += 1
                elif kind == "neighbor":
                    neighbor_count += 1
                elif kind == "chord_arpeggio":
                    arpeggio_count += 1
                elif kind in ("illegal_nct", "chord_repeat"):
                    illegal_offbeats += 1
                    beat_illegal += 1
        if beat_legal_flags[t] and beat_illegal == 0:
            offbeat_legal_beats += 1

    structure_counterpoint_score = struct_part + parallel_part

    # 4. Variation & Contrapuntal Musicality (max 0.30, gated by on_beat_legality_rate ** 2)
    chord_changes = 0
    inner_moves = 0
    for t in range(1, n_beats):
        if chords[t] != chords[t - 1]:
            chord_changes += 1
            k_prev = 2 * (t - 1) + 1
            k_curr = 2 * t
            a_moved = a_ev[k_curr][0] != a_ev[k_prev][0]
            t_moved = t_ev[k_curr][0] != t_ev[k_prev][0]
            if a_moved or t_moved:
                inner_moves += 1

    mobility_rate = inner_moves / max(1, chord_changes)
    mobility_frac = min(1.0, mobility_rate / 0.50)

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

    valid_ornaments = passing_count + neighbor_count + suspension_count + arpeggio_count
    if valid_ornaments <= 0:
        orn_frac = 0.0
    elif valid_ornaments < 6:
        orn_frac = valid_ornaments / 6.0
    elif valid_ornaments <= 12:
        orn_frac = 1.0
    else:
        orn_frac = max(0.5, 1.0 - (valid_ornaments - 12) / 12.0)

    non_reattack_rate = (
        1.0 - (static_reattack_beats / max(1, same_chord_beats))
        if same_chord_beats > 0
        else 1.0
    )
    raw_var = (
        0.04 * mobility_frac
        + 0.04 * non_reattack_rate
        + 0.10 * stagger_frac
        + 0.12 * orn_frac
    )
    offbeat_penalty = 0.025 * illegal_offbeats
    variation_musicality_score = max(0.0, raw_var - offbeat_penalty) * (on_beat_legality_rate ** 2)

    # 5. Mastery Bonus (max 0.05)
    bass_match_rate = bass_hits / n_beats
    mastery = (
        is_clean
        and on_beat_legality_rate == 1.0
        and bass_match_rate == 1.0
        and complete_hits == n_beats
        and illegal_offbeats == 0
        and total_parallel_violations == 0
        and crossing_errors == 0
        and range_errors == 0
        and spacing_errors == 0
        and doubling_errors == 0
        and static_reattack_beats == 0
        and valid_ornaments >= 4
        and staggered_beats >= 4
        and variation_musicality_score >= 0.24
    )
    mastery_bonus = 0.05 if mastery else 0.0

    total_score = round(
        format_score
        + harmony_score
        + structure_counterpoint_score
        + variation_musicality_score
        + mastery_bonus,
        6,
    )

    return {
        "format_score": round(format_score, 6),
        "harmony_score": round(harmony_score, 6),
        "structure_counterpoint_score": round(structure_counterpoint_score, 6),
        "variation_musicality_score": round(variation_musicality_score, 6),
        "mastery_bonus": round(mastery_bonus, 6),
        "total_score": total_score,
        "is_clean": is_clean,
        "format_ok": True,
        "on_beat_legality_rate": on_beat_legality_rate,
        "bass_match_rate": bass_match_rate,
        "completeness_rate": complete_hits / n_beats,
        "in_range_rate": in_range_hits / (3.0 * n_sub),
        "no_crossing_rate": no_crossing_hits / n_sub,
        "spacing_ok_rate": spacing_hits / n_sub,
        "doubling_ok_rate": doubling_hits / n_sub,
        "parallel_violations": total_parallel_violations,
        "illegal_offbeats": illegal_offbeats,
        "valid_ornaments": valid_ornaments,
        "passing_count": passing_count,
        "neighbor_count": neighbor_count,
        "suspension_count": suspension_count,
        "arpeggio_count": arpeggio_count,
        "tie_count": tie_count,
        "staggered_beats": staggered_beats,
        "static_reattack_beats": static_reattack_beats,
        "mobility_rate": mobility_rate,
        "mastery": mastery,
    }


def _score_batch_v2(completions, key, chords_json, s_tokens_json, field: str) -> list[float]:
    scores = []
    for comp, k, cj, sj in zip(completions, key, chords_json, s_tokens_json):
        res = evaluate_satb_v2_cached(_completion_to_text(comp), str(k), str(cj), str(sj))
        scores.append(float(res[field]))
    return scores


def format_reward_func(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
    return _score_batch_v2(completions, key, chords_json, s_tokens_json, "format_score")


def harmony_reward_func(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
    return _score_batch_v2(completions, key, chords_json, s_tokens_json, "harmony_score")


def structure_counterpoint_reward_func(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
    return _score_batch_v2(completions, key, chords_json, s_tokens_json, "structure_counterpoint_score")


def variation_musicality_reward_func(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
    return _score_batch_v2(completions, key, chords_json, s_tokens_json, "variation_musicality_score")


def mastery_bonus_func(prompts, completions, key, chords_json, s_tokens_json, **kwargs) -> list[float]:
    return _score_batch_v2(completions, key, chords_json, s_tokens_json, "mastery_bonus")


SATB_V2_REWARD_FUNCS = [
    format_reward_func,
    harmony_reward_func,
    structure_counterpoint_reward_func,
    variation_musicality_reward_func,
    mastery_bonus_func,
]


# ---------------------------------------------------------------------------
# Rhythmic 16-Beat Problem Generator, Gold DP Baseline & Ornament Arranger
# ---------------------------------------------------------------------------

# 16-beat (4 bars of 4/4) functional progressions (generally 2 beats/chord, cadence 1 beat/chord)
V2_PROGRESSIONS: dict[str, list[list[str]]] = {
    "C": [
        ["C", "C", "G/B", "G/B", "Am", "Am", "F", "F", "C/E", "C/E", "F", "F", "Dm", "G7", "C", "C"],
        ["C", "C", "Am", "Am", "F", "F", "G", "G", "C/E", "C/E", "Dm", "Dm", "G7", "G7", "C", "C"],
        ["C", "C", "F/A", "F/A", "G", "G", "C", "C", "Am", "Am", "Dm", "F", "G", "G7", "C", "C"],
        ["C", "C", "C", "C", "G", "G", "G", "G7", "Am", "Am", "Em", "Em", "F", "C", "G7", "C"],
    ],
    "G": [
        ["G", "G", "D/F#", "D/F#", "Em", "Em", "C", "C", "G/B", "G/B", "C", "C", "Am", "D7", "G", "G"],
        ["G", "G", "Em", "Em", "C", "C", "D", "D", "G/B", "G/B", "Am", "Am", "D7", "D7", "G", "G"],
        ["G", "G", "C/E", "C/E", "D", "D", "G", "G", "Em", "Em", "Am", "C", "D", "D7", "G", "G"],
        ["G", "G", "G", "G", "D", "D", "D", "D7", "Em", "Em", "Bm", "Bm", "C", "G", "D7", "G"],
    ],
    "D": [
        ["D", "D", "A/C#", "A/C#", "Bm", "Bm", "G", "G", "D/F#", "D/F#", "G", "G", "Em", "A7", "D", "D"],
        ["D", "D", "Bm", "Bm", "G", "G", "A", "A", "D/F#", "D/F#", "Em", "Em", "A7", "A7", "D", "D"],
        ["D", "D", "D", "D", "A", "A", "A", "A7", "Bm", "Bm", "G", "G", "D/F#", "Em", "A7", "D"],
    ],
    "F": [
        ["F", "F", "C/E", "C/E", "Dm", "Dm", "Bb", "Bb", "F/A", "F/A", "Bb", "Bb", "Gm", "C7", "F", "F"],
        ["F", "F", "Dm", "Dm", "Bb", "Bb", "C", "C", "F/A", "F/A", "Gm", "Gm", "C7", "C7", "F", "F"],
        ["F", "F", "F", "F", "C", "C", "C", "C7", "Dm", "Dm", "Am", "Am", "Bb", "F", "C7", "F"],
    ],
    "Am": [
        ["Am", "Am", "E/G#", "E/G#", "Am", "Am", "Dm", "Dm", "Am/C", "Am/C", "Dm", "Dm", "E", "E7", "Am", "Am"],
        ["Am", "Am", "F", "F", "Dm", "Dm", "E", "E", "Am/C", "Am/C", "F", "Dm", "E7", "E7", "Am", "Am"],
        ["Am", "Am", "Dm/F", "Dm/F", "E", "E", "Am", "Am", "F", "F", "Dm", "Dm", "E", "E7", "Am", "Am"],
        ["Am", "Am", "Am", "Am", "G", "G", "G", "G", "F", "F", "C", "C", "Dm", "E7", "Am", "Am"],
    ],
    "Dm": [
        ["Dm", "Dm", "A/C#", "A/C#", "Dm", "Dm", "Gm", "Gm", "Dm/F", "Dm/F", "Gm", "Gm", "A", "A7", "Dm", "Dm"],
        ["Dm", "Dm", "Bb", "Bb", "Gm", "Gm", "A", "A", "Dm/F", "Dm/F", "Bb", "Gm", "A7", "A7", "Dm", "Dm"],
        ["Dm", "Dm", "Dm", "Dm", "C", "C", "C", "C", "Bb", "Bb", "F", "F", "Gm", "A7", "Dm", "Dm"],
    ],
    "Em": [
        ["Em", "Em", "B/D#", "B/D#", "Em", "Em", "Am", "Am", "Em/G", "Em/G", "Am", "Am", "B", "B7", "Em", "Em"],
        ["Em", "Em", "C", "C", "Am", "Am", "B", "B", "Em/G", "Em/G", "C", "Am", "B7", "B7", "Em", "Em"],
        ["Em", "Em", "Em", "Em", "D", "D", "D", "D", "C", "C", "G", "G", "Am", "B7", "Em", "Em"],
    ],
}


def _pitches_for_pcs(pcs: frozenset[int], low: int, high: int) -> list[int]:
    return [p for p in range(low, high + 1) if (p % 12) in pcs]


@functools.lru_cache(maxsize=4096)
def _enumerate_v2_candidates(
    soprano_onbeat: int,
    chord_symbol: str,
    leading_pc: int,
) -> list[tuple[int, int, int]]:
    ch = parse_chord(chord_symbol)
    if (soprano_onbeat % 12) not in ch["chord_pcs"]:
        return []
    b_low, b_high = SATB_RANGES["B"]
    t_low, t_high = SATB_RANGES["T"]
    a_low, a_high = SATB_RANGES["A"]

    b_cands = [p for p in range(b_low, min(b_high, soprano_onbeat) + 1) if (p % 12) == ch["required_bass_pc"]]
    t_cands = _pitches_for_pcs(ch["chord_pcs"], t_low, min(t_high, soprano_onbeat))
    a_cands = _pitches_for_pcs(ch["chord_pcs"], max(a_low, soprano_onbeat - 12), min(a_high, soprano_onbeat))

    out: list[tuple[int, int, int]] = []
    s_pc = soprano_onbeat % 12
    for b in b_cands:
        b_pc = b % 12
        for a in a_cands:
            if a < b:
                continue
            a_pc = a % 12
            for t in t_cands:
                if not (b <= t <= a <= soprano_onbeat):
                    continue
                if (a - t) > 12:
                    continue
                pcs = (b_pc, t % 12, a_pc, s_pc)
                pc_set = set(pcs)
                if ch["is_seventh"]:
                    if not (ch["root_pc"] in pc_set and ch["third_pc"] in pc_set and ch["seventh_pc"] in pc_set):
                        continue
                else:
                    if not (ch["root_pc"] in pc_set and ch["third_pc"] in pc_set and ch["fifth_pc"] in pc_set):
                        continue
                counts = Counter(pcs)
                if counts[leading_pc] > 1:
                    continue
                if ch["is_seventh"] and counts[ch["seventh_pc"]] > 1:
                    continue
                if max(counts.values()) > 2:
                    continue
                out.append((b, t, a))
    return out


def _sample_rhythmic_soprano(
    key: str,
    chords: list[str],
    rng: random.Random,
    s_low: int = 65,
    s_high: int = 79,
) -> list[str] | None:
    """Sample a rhythmic 16-beat Soprano melody with quarter notes, ties, and eighth-note figures."""
    prefer_flats = key in KEY_PREFER_FLATS
    diatonic = KEY_DIATONIC_PCS[key]
    leading_pc = key_leading_tone_pc(key)
    parsed = [parse_chord(c) for c in chords]
    n_beats = len(chords)
    slot_opts = [
        [
            p
            for p in _pitches_for_pcs(ch["chord_pcs"], s_low, s_high)
            if _enumerate_v2_candidates(p, c_sym, leading_pc)
        ]
        for ch, c_sym in zip(parsed, chords)
    ]
    if any(not opts for opts in slot_opts):
        return None

    for _ in range(100):
        onbeats = [rng.choice(slot_opts[0])]
        ok = True
        for t in range(1, n_beats):
            prev = onbeats[-1]
            prev_ch = parsed[t - 1]
            if prev_ch["quality"] == "7" and prev_ch["seventh_pc"] is not None and (prev % 12) == prev_ch["seventh_pc"]:
                near = [p for p in slot_opts[t] if -2 <= (p - prev) <= -1]
            else:
                # Encourage singable melodic contour (steps & thirds, occasional 4th/5th)
                near = [p for p in slot_opts[t] if abs(p - prev) <= 5]
                if not near:
                    near = [p for p in slot_opts[t] if abs(p - prev) <= 7]
            if not near:
                ok = False
                break
            weights = [3.0 if 1 <= abs(p - prev) <= 2 else (1.8 if 3 <= abs(p - prev) <= 4 else 0.7) for p in near]
            onbeats.append(rng.choices(near, weights=weights, k=1)[0])
        if not ok or len(set(onbeats)) < 4:
            continue

        # End on tonic if possible
        tonic_pc = KEY_TONIC_PC[key]
        last_tonics = [p for p in slot_opts[-1] if (p % 12) == tonic_pc and abs(p - onbeats[-2]) <= 4]
        if last_tonics:
            onbeats[-1] = last_tonics[0]

        # Now add rhythmic subdivisions & ties on Soprano
        tokens: list[str] = []
        for t in range(n_beats):
            p = onbeats[t]
            ch = parsed[t]
            # Final beat: hold a half/quarter tonic (~ on beat 15 if same pitch as beat 14)
            if t == n_beats - 1:
                if p == onbeats[t - 1] and tokens[-1] == midi_to_note(p, prefer_flats):
                    tokens.append("~")
                else:
                    tokens.append(midi_to_note(p, prefer_flats))
                continue

            p_next = onbeats[t + 1]
            diff = p_next - p
            # 1. Passing eighth tone when next onbeat is 3 or 4 semitones away
            if abs(diff) in (3, 4) and rng.random() < 0.75:
                step = 1 if diff > 0 else -1
                cands = [p + step, p + 2 * step]
                mid_p = next((m for m in cands if (m % 12) in diatonic and 1 <= abs(p_next - m) <= 2), None)
                if mid_p is not None:
                    tokens.append(f"{midi_to_note(p, prefer_flats)}-{midi_to_note(mid_p, prefer_flats)}")
                    continue

            # 2. Chordal eighth-note skip on static beat (p == p_next) or rhythmic pulse
            if diff == 0 and rng.random() < 0.45:
                alt = [q for q in slot_opts[t] if 2 <= abs(q - p) <= 5 and abs(p_next - q) <= 5]
                if alt:
                    q = rng.choice(alt)
                    tokens.append(f"{midi_to_note(p, prefer_flats)}-{midi_to_note(q, prefer_flats)}")
                    continue

            # 3. Neighbor tone when p == p_next
            if diff == 0 and rng.random() < 0.35:
                neighs = [p + d for d in (1, 2, -1, -2) if ((p + d) % 12) in diatonic and s_low <= p + d <= s_high]
                if neighs:
                    nq = rng.choice(neighs)
                    tokens.append(f"{midi_to_note(p, prefer_flats)}-{midi_to_note(nq, prefer_flats)}")
                    continue

            # 4. Tie across beats if same pitch on weak beat (t odd)
            if t > 0 and t % 2 == 1 and p == onbeats[t - 1] and "-" not in tokens[-1] and rng.random() < 0.35:
                tokens.append("~")
                continue

            tokens.append(midi_to_note(p, prefer_flats))

        # Require genuinely rhythmic Soprano (>= 3 eighth figures and >= 1 tie)
        n_eighths = sum(1 for tk in tokens if "-" in tk)
        if n_eighths >= 3:
            return tokens
    return None


def solve_gold_dp_v2(
    key: str,
    chords: list[str],
    s_tokens: list[str],
) -> list[tuple[int, int, int]] | None:
    """Solve 16-beat quarter-note Gold DP skeleton respecting Soprano's rhythmic eighth notes."""
    s_ev = expand_voice_tokens(s_tokens)
    if s_ev is None:
        return None
    n = len(chords)
    leading_pc = key_leading_tone_pc(key)
    parsed_chords = [parse_chord(c) for c in chords]

    cands_per_beat = [
        _enumerate_v2_candidates(s_ev[2 * t][0], chords[t], leading_pc)
        for t in range(n)
    ]
    if any(not c for c in cands_per_beat):
        return None

    dp_cost = [
        0.05 * abs((s_ev[0][0] - a) - (a - t)) + 0.02 * abs(b - 48)
        for (b, t, a) in cands_per_beat[0]
    ]
    backptrs: list[list[int]] = []

    for beat in range(1, n):
        s_prev_sub1 = s_ev[2 * (beat - 1) + 1][0]
        s_curr_sub0 = s_ev[2 * beat][0]
        s_curr_sub1 = s_ev[2 * beat + 1][0]
        ch_prev = parsed_chords[beat - 1]

        prev_cands = cands_per_beat[beat - 1]
        curr_cands = cands_per_beat[beat]
        new_cost = [float("inf")] * len(curr_cands)
        bp = [-1] * len(curr_cands)

        for j, (b2, t2, a2) in enumerate(curr_cands):
            # Also check Soprano sub0 -> sub1 on current beat (B/T/A steady, S moves)
            if not (b2 <= t2 <= a2 <= s_curr_sub1):
                continue
            if (s_curr_sub1 - a2) > 12:
                continue

            v2_sub0 = (b2, t2, a2, s_curr_sub0)
            best_c = float("inf")
            best_i = -1
            for i, (b1, t1, a1) in enumerate(prev_cands):
                if dp_cost[i] == float("inf"):
                    continue
                v1_sub1 = (b1, t1, a1, s_prev_sub1)
                if count_parallel_violations(v1_sub1, v2_sub0) > 0:
                    continue
                if has_voice_overlap(v1_sub1, v2_sub0):
                    continue

                da = abs(a2 - a1)
                dt = abs(t2 - t1)
                if da > 5 or dt > 5:
                    continue

                # Dominant 7th resolution
                if ch_prev["quality"] == "7" and ch_prev["seventh_pc"] is not None:
                    holders = [k for k in range(4) if (v1_sub1[k] % 12) == ch_prev["seventh_pc"]]
                    if not holders or not all(-2 <= (v2_sub0[k] - v1_sub1[k]) <= -1 for k in holders):
                        continue

                # Encourage inner-voice motion when chord changes
                static_pen = 0.35 if (chords[beat] != chords[beat - 1] and da == 0 and dt == 0) else 0.0
                step_cost = 1.1 * (da + dt) + 0.15 * abs(b2 - b1) + static_pen
                tot = dp_cost[i] + step_cost
                if tot < best_c:
                    best_c = tot
                    best_i = i

            new_cost[j] = best_c
            bp[j] = best_i

        if all(c == float("inf") for c in new_cost):
            return None
        dp_cost = new_cost
        backptrs.append(bp)

    best_last = min(range(len(dp_cost)), key=lambda idx: dp_cost[idx])
    if dp_cost[best_last] == float("inf"):
        return None
    path = [best_last]
    cur = best_last
    for beat in range(n - 2, -1, -1):
        cur = backptrs[beat][cur]
        path.append(cur)
    path.reverse()
    return [cands_per_beat[t][idx] for t, idx in enumerate(path)]


def format_satb_v2_completion(
    b_toks: list[str],
    t_toks: list[str],
    a_toks: list[str],
) -> str:
    lines = ["<satb>"]
    for idx, (bt, tt, at) in enumerate(zip(b_toks, t_toks, a_toks), start=1):
        lines.append(f"{idx}: B={bt} T={tt} A={at}")
    lines.append("</satb>")
    return "\n".join(lines)


def tie_gold_dp(
    key: str,
    chords: list[str],
    dp_bta: list[tuple[int, int, int]],
) -> tuple[list[str], list[str], list[str]]:
    """Convert consecutive identical pitches on repeated chords of a Gold DP skeleton into '~' ties."""
    prefer_flats = key in KEY_PREFER_FLATS
    voices: list[list[str]] = [[], [], []]
    for v_idx in range(3):
        for t in range(len(chords)):
            p = dp_bta[t][v_idx]
            if t > 0 and chords[t] == chords[t - 1] and p == dp_bta[t - 1][v_idx]:
                voices[v_idx].append("~")
            else:
                voices[v_idx].append(midi_to_note(p, prefer_flats))
    return voices[0], voices[1], voices[2]


def ornament_gold_dp(
    key: str,
    chords: list[str],
    s_tokens: list[str],
    dp_bta: list[tuple[int, int, int]],
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """Transform a Gold DP quarter-note skeleton into a verified contrapuntal v2 arrangement.

    Proposes passing tones, neighbor tones, suspensions, chordal arpeggios, and ties,
    committing each edit ONLY if all hard counterpoint & harmony rules remain 0-violation.
    """
    rng = random.Random(seed)
    prefer_flats = key in KEY_PREFER_FLATS
    diatonic = KEY_DIATONIC_PCS[key]
    n_beats = len(chords)

    voice_toks = [
        [midi_to_note(dp_bta[t][0], prefer_flats) for t in range(n_beats)],
        [midi_to_note(dp_bta[t][1], prefer_flats) for t in range(n_beats)],
        [midi_to_note(dp_bta[t][2], prefer_flats) for t in range(n_beats)],
    ]

    def _current_score() -> dict:
        txt = format_satb_v2_completion(voice_toks[0], voice_toks[1], voice_toks[2])
        return evaluate_satb_v2(txt, key, chords, s_tokens)

    def _try_edit(v_idx: int, t: int, new_tok: str) -> bool:
        # Enforce staggered texture: at most 2 accompaniment voices active with eighths/ties per beat
        active_other = sum(
            1
            for ov in range(3)
            if ov != v_idx and ("-" in voice_toks[ov][t] or voice_toks[ov][t] == "~")
        )
        if ("-" in new_tok or new_tok == "~") and active_other >= 2:
            return False

        old_tok = voice_toks[v_idx][t]
        voice_toks[v_idx][t] = new_tok
        ev = _current_score()
        ok = (
            ev["format_ok"]
            and ev["on_beat_legality_rate"] == 1.0
            and ev["bass_match_rate"] == 1.0
            and ev["completeness_rate"] == 1.0
            and ev["in_range_rate"] == 1.0
            and ev["no_crossing_rate"] == 1.0
            and ev["spacing_ok_rate"] == 1.0
            and ev["doubling_ok_rate"] == 1.0
            and ev["parallel_violations"] == 0
            and ev["illegal_offbeats"] == 0
        )
        if not ok:
            voice_toks[v_idx][t] = old_tok
            return False
        return True

    # Pass 1: Deterministic Passing Tones (T -> A -> B) & Stepwise Suspensions on even beats
    for t in range(n_beats - 1):
        for v_idx in (1, 2, 0):
            if _current_score()["valid_ornaments"] >= 10:
                break
            p_curr = dp_bta[t][v_idx]
            p_next = dp_bta[t + 1][v_idx]
            diff = p_next - p_curr

            # 1a. Passing tone on 3 or 4 semitone melodic span
            if abs(diff) in (3, 4) and "-" not in voice_toks[v_idx][t]:
                step = 1 if diff > 0 else -1
                for cand_off in (2 * step, step):
                    mid_p = p_curr + cand_off
                    if (mid_p % 12) in diatonic and 1 <= abs(p_next - mid_p) <= 2:
                        tok = f"{midi_to_note(p_curr, prefer_flats)}-{midi_to_note(mid_p, prefer_flats)}"
                        if _try_edit(v_idx, t, tok):
                            break

            # 1b. Suspension (~-resolve) on T or A at even beats (bar downbeat / half-bar)
            if v_idx in (1, 2) and t >= 2 and (t % 2 == 0) and voice_toks[v_idx][t] == midi_to_note(p_curr, prefer_flats):
                p_prev = dp_bta[t - 1][v_idx]
                if 1 <= (p_prev - p_curr) <= 2 and "-" not in voice_toks[v_idx][t - 1] and "~" not in voice_toks[v_idx][t - 1]:
                    tok = f"~-{midi_to_note(p_curr, prefer_flats)}"
                    _try_edit(v_idx, t, tok)

    # Pass 2: Structured Even-Beat (weak quarter: t=1,3,5,...) Chordal Arpeggios, then odd beats
    beat_order = list(range(1, n_beats - 1, 2)) + list(range(0, n_beats - 1, 2))
    for t in beat_order:
        ev_now = _current_score()
        if ev_now["valid_ornaments"] >= 8 and ev_now["staggered_beats"] >= 7:
            break
        voice_order = (0, 1, 2) if (t % 4 == 1) else ((1, 2, 0) if (t % 4 == 3) else (2, 1, 0))
        for v_idx in voice_order:
            ev_now = _current_score()
            if ev_now["valid_ornaments"] >= 8 and ev_now["staggered_beats"] >= 7:
                break
            if "-" in voice_toks[v_idx][t] or "~" in voice_toks[v_idx][t]:
                continue
            p_curr = dp_bta[t][v_idx]
            ch = parse_chord(chords[t])
            v_name = ("B", "T", "A")[v_idx]
            low, high = SATB_RANGES[v_name]
            arp_cands = sorted(
                (q for q in _pitches_for_pcs(ch["chord_pcs"], low, high) if 3 <= abs(q - p_curr) <= 7),
                key=lambda q: (abs(q - p_curr), rng.random()),
            )
            for q in arp_cands[:4]:
                tok = f"{midi_to_note(p_curr, prefer_flats)}-{midi_to_note(q, prefer_flats)}"
                if _try_edit(v_idx, t, tok):
                    break

    # Pass 3: Neighbor tones on remaining static beats (under target < 8 ornaments)
    for t in beat_order:
        ev_now = _current_score()
        if ev_now["valid_ornaments"] >= 8 or (ev_now["variation_musicality_score"] >= 0.28 and ev_now["mastery"]):
            break
        for v_idx in (2, 1, 0):
            ev_now = _current_score()
            if ev_now["valid_ornaments"] >= 10:
                break
            if "-" in voice_toks[v_idx][t] or "~" in voice_toks[v_idx][t]:
                continue
            p_curr = dp_bta[t][v_idx]
            p_next = dp_bta[t + 1][v_idx]
            if p_curr == p_next:
                v_name = ("B", "T", "A")[v_idx]
                low, high = SATB_RANGES[v_name]
                neighs = [
                    p_curr + d
                    for d in (-2, -1, 1, 2)
                    if low <= p_curr + d <= high and ((p_curr + d) % 12) in diatonic
                ]
                rng.shuffle(neighs)
                for nq in neighs:
                    tok = f"{midi_to_note(p_curr, prefer_flats)}-{midi_to_note(nq, prefer_flats)}"
                    if _try_edit(v_idx, t, tok):
                        break

    # Pass 4: Convert remaining static quarter-note re-attacks on repeated chords into '~' ties
    for t in range(1, n_beats):
        if chords[t] != chords[t - 1]:
            continue
        for v_idx in range(3):
            tok = voice_toks[v_idx][t].strip()
            if "-" in tok or tok == "~":
                continue
            ev_v = expand_voice_tokens(voice_toks[v_idx])
            if ev_v is None:
                continue
            if ev_v[2 * t][0] == ev_v[2 * t - 1][0]:
                old_tok = voice_toks[v_idx][t]
                voice_toks[v_idx][t] = "~"
                ev_chk = _current_score()
                ok_tie = (
                    ev_chk["format_ok"]
                    and ev_chk["on_beat_legality_rate"] == 1.0
                    and ev_chk["bass_match_rate"] == 1.0
                    and ev_chk["completeness_rate"] == 1.0
                    and ev_chk["in_range_rate"] == 1.0
                    and ev_chk["no_crossing_rate"] == 1.0
                    and ev_chk["spacing_ok_rate"] == 1.0
                    and ev_chk["doubling_ok_rate"] == 1.0
                    and ev_chk["parallel_violations"] == 0
                    and ev_chk["illegal_offbeats"] == 0
                )
                if not ok_tie:
                    voice_toks[v_idx][t] = old_tok

    return voice_toks[0], voice_toks[1], voice_toks[2]


def generate_rhythmic_problem(
    key: str,
    seed: int = 42,
) -> tuple[list[str], list[str], list[tuple[int, int, int]]]:
    """Generate a 16-beat rhythmic Soprano + chords problem guaranteed to have a Gold DP skeleton."""
    rng = random.Random(seed)
    progs = V2_PROGRESSIONS[key]
    for attempt in range(400):
        chords = list(rng.choice(progs))
        s_tokens = _sample_rhythmic_soprano(key, chords, rng)
        if s_tokens is None:
            continue
        dp_bta = solve_gold_dp_v2(key, chords, s_tokens)
        if dp_bta is not None:
            return chords, s_tokens, dp_bta
    raise RuntimeError(f"Could not generate v2 problem for key={key}")


# ---------------------------------------------------------------------------
# Tie-Aware Exporters (4-Voice Grand-Staff ABC & Multi-Instrument Type-1 MIDI)
# ---------------------------------------------------------------------------


def _merge_tied_subbeats(events: list[tuple[int, bool]]) -> list[tuple[int, int, int]]:
    """Convert 32 sub-beat (pitch, is_onset) events into [(start_sub, len_subs, pitch), ...]."""
    notes: list[tuple[int, int, int]] = []
    cur_start = 0
    cur_pitch = events[0][0]
    for k in range(1, len(events)):
        p, is_on = events[k]
        if is_on or p != cur_pitch:
            notes.append((cur_start, k - cur_start, cur_pitch))
            cur_start = k
            cur_pitch = p
    notes.append((cur_start, len(events) - cur_start, cur_pitch))
    return notes


def satb_v2_to_abc(
    key: str,
    chords: list[str],
    s_tokens: list[str],
    b_toks: list[str],
    t_toks: list[str],
    a_toks: list[str],
    title: str = "SATB v2 Accompaniment",
) -> str:
    """Export 16-beat SATB v2 arrangement into 4-voice Grand-Staff ABC (L:1/8)."""
    s_ev = expand_voice_tokens(s_tokens)
    b_ev = expand_voice_tokens(b_toks)
    t_ev = expand_voice_tokens(t_toks)
    a_ev = expand_voice_tokens(a_toks)
    assert s_ev and b_ev and t_ev and a_ev

    def _render_voice(ev: list[tuple[int, bool]], with_chords: bool = False) -> str:
        # Render bar-by-bar (each bar = 8 eighth sub-beats)
        bar_strs: list[str] = []
        for bar in range(4):
            bar_start = bar * 8
            bar_end = bar_start + 8
            # Slice merged notes within bar (splitting ties cleanly at barline)
            merged = _merge_tied_subbeats(ev)
            parts: list[str] = []
            for st, ln, pitch in merged:
                ov_start = max(st, bar_start)
                ov_end = min(st + ln, bar_end)
                if ov_start >= ov_end:
                    continue
                dur = ov_end - ov_start
                abc_p = midi_to_abc_pitch(pitch, key=key)
                dur_str = "" if dur == 1 else str(dur)
                tie_suffix = "-" if (st + ln) > bar_end else ""
                chord_prefix = ""
                if with_chords and ov_start % 2 == 0:
                    beat_idx = ov_start // 2
                    if beat_idx == 0 or chords[beat_idx] != chords[beat_idx - 1]:
                        chord_prefix = f'"{chords[beat_idx]}"'
                parts.append(f"{chord_prefix}{abc_p}{dur_str}{tie_suffix}")
            bar_strs.append(" ".join(parts))
        return " | ".join(bar_strs) + " |"

    lines = [
        "X:1",
        f"T:{title}",
        "M:4/4",
        "L:1/8",
        f"K:{key}",
        "%%score (1 2) (3 4)",
        'V:1 clef=treble name="Soprano"',
        _render_voice(s_ev, with_chords=True),
        'V:2 clef=treble name="Alto"',
        _render_voice(a_ev, with_chords=False),
        'V:3 clef=bass name="Tenor"',
        _render_voice(t_ev, with_chords=False),
        'V:4 clef=bass name="Bass"',
        _render_voice(b_ev, with_chords=False),
    ]
    return "\n".join(lines) + "\n"


def _vlq(value: int) -> bytes:
    buf = [value & 0x7F]
    value >>= 7
    while value:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    buf.reverse()
    return bytes(buf)


def _midi_track_chunk(events: list[bytes]) -> bytes:
    body = b"".join(events) + b"\x00\xFF\x2F\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + body


def write_satb_v2_midi(
    out_path: str,
    s_tokens: list[str],
    b_toks: list[str],
    t_toks: list[str],
    a_toks: list[str],
    bpm: int = 104,
    gate: float = 0.94,
) -> str:
    """Write tie-merged Type-1 4-track MIDI with Lead Flute melody + softer Piano SATB accomp."""
    s_ev = expand_voice_tokens(s_tokens)
    b_ev = expand_voice_tokens(b_toks)
    t_ev = expand_voice_tokens(t_toks)
    a_ev = expand_voice_tokens(a_toks)
    assert s_ev and b_ev and t_ev and a_ev

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tpqn = 480
    eighth_ticks = tpqn // 2  # 240 ticks per eighth sub-beat
    tempo_us = int(round(60_000_000 / max(1, bpm)))

    voice_specs = [
        ("Lead Melody (Soprano)", 73, 110, s_ev),  # GM 73 = Flute
        ("Alto Accomp", 0, 66, a_ev),
        ("Tenor Accomp", 0, 66, t_ev),
        ("Bass Accomp", 0, 74, b_ev),
    ]

    chunks: list[bytes] = []
    for ch, (name, program, base_vel, ev_list) in enumerate(voice_specs):
        ev_bytes: list[bytes] = []
        if ch == 0:
            ev_bytes.append(b"\x00\xFF\x51\x03" + tempo_us.to_bytes(3, "big"))
        name_bytes = name.encode("ascii")
        ev_bytes.append(b"\x00\xFF\x03" + _vlq(len(name_bytes)) + name_bytes)
        ev_bytes.append(b"\x00" + bytes([0xC0 | ch, program & 0x7F]))

        merged = _merge_tied_subbeats(ev_list)
        cur_tick = 0
        for st, ln, pitch in merged:
            start_tick = st * eighth_ticks
            dur_ticks = ln * eighth_ticks
            on_ticks = max(1, int(round(dur_ticks * gate)))
            delta_start = max(0, start_tick - cur_tick)

            # Subtle bar-downbeat accent for natural phrasing
            vel = min(127, base_vel + (6 if st % 8 == 0 else 0))
            p = max(0, min(127, int(pitch)))
            ev_bytes.append(_vlq(delta_start) + bytes([0x90 | ch, p, vel]))
            ev_bytes.append(_vlq(on_ticks) + bytes([0x80 | ch, p, 0]))
            cur_tick = start_tick + on_ticks

        chunks.append(_midi_track_chunk(ev_bytes))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), tpqn)
    with open(out_path, "wb") as f:
        f.write(header + b"".join(chunks))
    return out_path


# ---------------------------------------------------------------------------
# Prompt Formatting & Disjoint SFT / GRPO / Eval Dataset Builder
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_V2 = (
    "You are an expert contrapuntal harmony arranger writing musical 4-part SATB accompaniment.\n"
    "Given the key, meter (4/4), and 16 quarter-beat slots with chord symbols and Soprano melody (S),\n"
    "write Bass (B), Tenor (T), and Alto (A) voices wrapped ONLY in <satb>...</satb>.\n"
    "Token grammar per beat:\n"
    "- `note` (quarter note, e.g. C4)\n"
    "- `note1-note2` (two eighth notes, e.g. C3-D3 for passing/neighbor/arpeggio motion)\n"
    "- `~` (tied sustain from previous beat)\n"
    "- `~-note2` (tied suspension resolving on the second eighth note)\n"
    "Rules: valid chord tones or suspensions on beat heads, exact bass/inversion, complete chords,\n"
    "B<=T<=A<=S, upper spacing <=12 semitones, no doubled leading tone/7th, zero parallel 5ths/8ves,\n"
    "and tasteful contrapuntal variation (avoid frozen inner voices).\n"
    "On repeated chords across consecutive beats, use `~` ties or eighth-note counterpoint instead of re-striking identical block chords.\n"
    "Beat 1 MUST start with concrete notes (NEVER ~ or ~-note on beat 1), and never use ~-note to repeat the same pitch.\n"
    "Example:\n"
    "<satb>\n"
    "1: B=C3 T=E3 A=G4\n"
    "2: B=C3-D3 T=~ A=G4-F4\n"
    "</satb>"
)


def make_satb_v2_prompt_row(
    key: str,
    chords: list[str],
    s_tokens: list[str],
    b_toks: list[str] | None = None,
    t_toks: list[str] | None = None,
    a_toks: list[str] | None = None,
    gold_dp_completion: str | None = None,
    gold_dp_score: float | None = None,
) -> dict:
    slot_lines = [
        f"{idx}: {ch} | S={stok}"
        for idx, (ch, stok) in enumerate(zip(chords, s_tokens), start=1)
    ]
    user_msg = (
        f"Arrange a rhythmic contrapuntal SATB accompaniment for this 16-beat (4-bar, 4/4) melody.\n"
        f"Key: {key}\n"
        f"Input beats:\n"
        + "\n".join(slot_lines)
        + "\nReturn only <satb>...</satb>."
    )
    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
        {"role": "user", "content": user_msg},
    ]
    row = {
        "prompt": prompt_msgs,
        "key": key,
        "chords_json": json.dumps(list(chords)),
        "s_tokens_json": json.dumps(list(s_tokens)),
    }
    if gold_dp_completion is not None:
        row["gold_dp_completion"] = gold_dp_completion
    if gold_dp_score is not None:
        row["gold_dp_score"] = float(gold_dp_score)
    if b_toks is not None and t_toks is not None and a_toks is not None:
        comp = format_satb_v2_completion(b_toks, t_toks, a_toks)
        row["completion"] = comp
        row["messages"] = prompt_msgs + [{"role": "assistant", "content": comp}]
    return row


def build_satb_v2_splits(
    num_sft: int = 600,
    num_grpo: int = 600,
    num_eval: int = 30,
    orn_ratio: float = 0.90,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Build disjoint v2.3 splits: 600 SFT (10% Tied Gold DP + 90% Learnable Ornamented+Tied), 600 GRPO, 30 Eval."""
    rng = random.Random(seed)
    seen: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()

    def _next_problem(key: str):
        for _ in range(2000):
            sub_seed = rng.randint(0, 10_000_000)
            chords, s_tokens, dp_bta = generate_rhythmic_problem(key=key, seed=sub_seed)
            sig = (key, tuple(chords), tuple(s_tokens))
            if sig in seen:
                continue
            prefer_flats = key in KEY_PREFER_FLATS
            b_dp = [midi_to_note(x[0], prefer_flats) for x in dp_bta]
            t_dp = [midi_to_note(x[1], prefer_flats) for x in dp_bta]
            a_dp = [midi_to_note(x[2], prefer_flats) for x in dp_bta]
            dp_comp = format_satb_v2_completion(b_dp, t_dp, a_dp)
            ev_dp = evaluate_satb_v2(dp_comp, key, chords, s_tokens)
            if (
                ev_dp["on_beat_legality_rate"] != 1.0
                or ev_dp["bass_match_rate"] != 1.0
                or ev_dp["parallel_violations"] != 0
            ):
                continue
            seen.add(sig)
            return chords, s_tokens, dp_bta, (b_dp, t_dp, a_dp), dp_comp, ev_dp
        raise RuntimeError(f"Failed to sample unique v2 problem for key={key}")

    # 1. Stratified Eval (30 held-out prompts)
    eval_rows: list[dict] = []
    for idx in range(num_eval):
        k = KEYS[idx % len(KEYS)]
        chords, s_tokens, dp_bta, (b_dp, t_dp, a_dp), dp_comp, ev_dp = _next_problem(k)
        eval_rows.append(
            make_satb_v2_prompt_row(
                key=k,
                chords=chords,
                s_tokens=s_tokens,
                gold_dp_completion=dp_comp,
                gold_dp_score=ev_dp["total_score"],
            )
        )

    # 2. SFT Cold-Start (40% Tied Gold DP + 60% Ornamented+Tied)
    n_orn = round(num_sft * orn_ratio)
    sft_rows: list[dict] = []
    for idx in range(num_sft):
        k = KEYS[idx % len(KEYS)]
        use_orn = idx < n_orn
        chords, s_tokens, dp_bta, (b_dp, t_dp, a_dp), dp_comp, ev_dp = _next_problem(k)
        b_tied, t_tied, a_tied = tie_gold_dp(k, chords, dp_bta)
        if use_orn:
            b_orn, t_orn, a_orn = ornament_gold_dp(
                k, chords, s_tokens, dp_bta, seed=rng.randint(0, 10_000_000)
            )
            ev_orn = evaluate_satb_v2(
                format_satb_v2_completion(b_orn, t_orn, a_orn), k, chords, s_tokens
            )
            if (
                ev_orn["parallel_violations"] == 0
                and ev_orn["illegal_offbeats"] == 0
                and ev_orn["static_reattack_beats"] == 0
                and ev_orn["valid_ornaments"] >= 2
            ):
                b_use, t_use, a_use = b_orn, t_orn, a_orn
            else:
                b_use, t_use, a_use = b_tied, t_tied, a_tied
        else:
            b_use, t_use, a_use = b_tied, t_tied, a_tied

        sft_rows.append(
            make_satb_v2_prompt_row(
                key=k,
                chords=chords,
                s_tokens=s_tokens,
                b_toks=b_use,
                t_toks=t_use,
                a_toks=a_use,
            )
        )
    rng.shuffle(sft_rows)

    # 3. GRPO Train (600 fresh held-out prompts)
    grpo_rows: list[dict] = []
    for idx in range(num_grpo):
        k = KEYS[idx % len(KEYS)]
        chords, s_tokens, _, _, _, _ = _next_problem(k)
        grpo_rows.append(
            make_satb_v2_prompt_row(
                key=k,
                chords=chords,
                s_tokens=s_tokens,
            )
        )

    return sft_rows, grpo_rows, eval_rows

