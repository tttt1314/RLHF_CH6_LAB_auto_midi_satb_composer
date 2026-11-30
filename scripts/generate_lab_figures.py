#!/usr/bin/env python3
"""Generate 3 publication-grade figures for RLHF Chapter 6 SATB Lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"

# Remove thin Light Heiti font and prefer STHeiti Medium / Arial Unicode MS so text is never hairline thin.
_MEDIUM_FONT = Path("/System/Library/Fonts/STHeiti Medium.ttc")
if _MEDIUM_FONT.exists():
    fm.fontManager.ttflist = [
        f for f in fm.fontManager.ttflist if "STHeiti Light" not in f.fname
    ]
    fm.fontManager.addfont(str(_MEDIUM_FONT))

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.default"] = "regular"

DIATONIC_IDX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}


def note_diatonic_step(name: str) -> int:
    """Return diatonic step relative to C4=0 (E4=2, G4=4, G2=-10)."""
    letter = name[0].upper()
    octave = int(name[-1])
    return (octave - 4) * 7 + DIATONIC_IDX[letter]


def draw_grand_staff(ax, x0: float, x1: float, base_bass: float = 0.0, base_treble: float = 7.5):
    """Draw 5-line bass + 5-line treble grand staff with barlines and clef markers."""
    for i in range(5):
        ax.plot([x0, x1], [base_bass + i, base_bass + i], color="#475569", lw=1.0, zorder=1)
        ax.plot([x0, x1], [base_treble + i, base_treble + i], color="#475569", lw=1.0, zorder=1)
    ax.plot([x0, x0], [base_bass, base_treble + 4], color="#1e293b", lw=2.0, zorder=2)
    ax.plot([x1, x1], [base_bass, base_treble + 4], color="#1e293b", lw=1.8, zorder=2)
    ax.text(x0 + 0.16, base_treble + 2.0, "G\nTreble", fontsize=7.5, fontweight="bold", color="#334155", va="center", ha="left")
    ax.text(x0 + 0.16, base_bass + 2.0, "F\nBass", fontsize=7.5, fontweight="bold", color="#334155", va="center", ha="left")


def step_to_y(step: int, staff: str, base_bass: float = 0.0, base_treble: float = 7.5) -> float:
    if staff == "treble":
        return base_treble + (step - 2) * 0.5
    return base_bass + (step + 10) * 0.5


def draw_note(
    ax,
    x: float,
    note_name: str,
    staff: str,
    color: str = "#0f172a",
    stem_dir: str = "up",
    stem_len: float = 2.1,
    label: str | None = None,
    label_dx: float = 0.0,
    label_dy: float = 0.0,
    hollow: bool = False,
    accidental: str = "",
    base_bass: float = 0.0,
    base_treble: float = 7.5,
) -> float:
    step = note_diatonic_step(note_name)
    y = step_to_y(step, staff, base_bass=base_bass, base_treble=base_treble)

    if staff == "treble" and step <= 0:
        for ls in range(0, step - 1, -2):
            ly = step_to_y(ls, "treble", base_bass, base_treble)
            ax.plot([x - 0.34, x + 0.34], [ly, ly], color="#334155", lw=1.1, zorder=2)
    elif staff == "bass" and step >= 0:
        for ls in range(0, step + 1, 2):
            ly = step_to_y(ls, "bass", base_bass, base_treble)
            ax.plot([x - 0.34, x + 0.34], [ly, ly], color="#334155", lw=1.1, zorder=2)

    fc = "white" if hollow else color
    head = Ellipse((x, y), width=0.42, height=0.62, angle=20, facecolor=fc, edgecolor=color, lw=1.6, zorder=4)
    ax.add_patch(head)

    if accidental:
        ax.text(x - 0.36, y, accidental, fontsize=10, fontweight="bold", color=color, va="center", ha="right", zorder=5)

    if stem_dir == "up":
        sx = x + 0.18
        ax.plot([sx, sx], [y, y + stem_len], color=color, lw=1.4, zorder=3)
    elif stem_dir == "down":
        sx = x - 0.18
        ax.plot([sx, sx], [y, y - stem_len], color=color, lw=1.4, zorder=3)

    if label:
        ax.text(
            x + label_dx,
            y + label_dy,
            label,
            fontsize=8.2,
            fontweight="bold",
            color=color,
            va="center",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, alpha=0.92, lw=0.75),
            zorder=6,
        )
    return y


def build_counterpoint_staff_figure() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4), dpi=180)
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle(
        "用五線譜看懂「對位法環境」：RL 的加分（Reward）與扣分（Penalty）從何而來？",
        fontsize=15.5,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )

    ax = axes[0, 0]
    ax.set_facecolor("white")
    draw_grand_staff(ax, 0.2, 9.8)
    ax.plot([5.1, 5.1], [0.0, 11.5], color="#94a3b8", lw=1.3, ls="--")
    ax.set_title("1. 聲部排列順序 (Voice Spacing & No Crossing)", fontsize=11.5, fontweight="bold", color="#1e293b", pad=8)

    ax.text(2.8, 13.3, "[OK] Beat 1: B <= T <= A <= S (+0.04)", fontsize=9.8, fontweight="bold", color="#15803d", ha="center")
    ax.text(3.05, -1.35, "Beat 1 (正常排列)", fontsize=8.4, color="#15803d", ha="center")
    draw_note(ax, 3.05, "C5", "treble", "#15803d", "up", stem_len=1.8, label="S: C5", label_dx=-1.02)
    ya1_p1 = draw_note(ax, 3.05, "E4", "treble", "#15803d", "down", stem_len=1.8, label="A: E4", label_dx=-1.02)
    yt1_p1 = draw_note(ax, 3.05, "G3", "bass", "#15803d", "up", stem_len=1.8, label="T: G3", label_dx=-1.02)
    draw_note(ax, 3.05, "C3", "bass", "#15803d", "down", stem_len=1.8, label="B: C3", label_dx=-1.02)

    ax.text(7.5, 13.3, "[BAD] Beat 2: T 與 A 交叉 (T > A)", fontsize=9.8, fontweight="bold", color="#b91c1c", ha="center")
    ax.text(7.05, -1.35, "Beat 2 (聲部交叉)", fontsize=8.4, color="#b91c1c", ha="center")
    draw_note(ax, 7.05, "C5", "treble", "#334155", "up", stem_len=1.8, label="S: C5", label_dx=1.12)
    yt2_p1 = draw_note(ax, 7.05, "F4", "treble", "#d97706", "up", stem_len=1.7, label="T: F4 (!)", label_dx=1.18, label_dy=0.22)
    ya2_p1 = draw_note(ax, 7.05, "C4", "treble", "#dc2626", "down", stem_len=1.7, label="A: C4 (!)", label_dx=1.18, label_dy=-0.22)
    draw_note(ax, 7.05, "C3", "bass", "#334155", "down", stem_len=1.8, label="B: C3", label_dx=1.12)

    # Two left-to-right arrows clearly showing Alto descending and Tenor ascending & crossing
    ax.add_patch(
        FancyArrowPatch(
            (3.38, ya1_p1),
            (6.72, ya2_p1),
            arrowstyle="->",
            color="#dc2626",
            lw=2.3,
            mutation_scale=14,
            zorder=5,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (3.38, yt1_p1),
            (6.72, yt2_p1),
            arrowstyle="->",
            color="#d97706",
            lw=2.3,
            mutation_scale=14,
            zorder=5,
        )
    )
    ax.text(4.65, 7.45, "A 往下降", fontsize=8.3, fontweight="bold", color="#dc2626", ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)
    ax.text(4.55, 4.70, "T 往上升", fontsize=8.3, fontweight="bold", color="#d97706", ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)
    ax.text(5.82, 5.75, "交叉! (扣結構分)", fontsize=8.5, fontweight="bold", color="#b91c1c", ha="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#fef2f2", ec="#dc2626", lw=0.8), zorder=7)

    ax = axes[0, 1]
    ax.set_facecolor("white")
    draw_grand_staff(ax, 0.2, 9.8)
    ax.plot([5.1, 5.1], [0.0, 11.5], color="#94a3b8", lw=1.3, ls="--")
    ax.set_title("2. 平行五度禁忌 (Parallel 5ths vs Contrary Motion)", fontsize=11.5, fontweight="bold", color="#1e293b", pad=8)

    ax.text(2.9, 13.3, r"[BAD] 平行五度 ($0.76^{\mathrm{violations}}$ 衰減)", fontsize=10, fontweight="bold", color="#b91c1c", ha="center")
    yt1 = draw_note(ax, 2.2, "G3", "bass", "#b91c1c", "up", stem_len=1.65, label="G3", label_dx=-0.55)
    yb1 = draw_note(ax, 2.2, "C3", "bass", "#b91c1c", "down", stem_len=1.65, label="C3", label_dx=-0.55)
    yt2 = draw_note(ax, 3.8, "A3", "bass", "#b91c1c", "up", stem_len=1.65, label="A3", label_dx=0.58)
    yb2 = draw_note(ax, 3.8, "D3", "bass", "#b91c1c", "down", stem_len=1.65, label="D3", label_dx=0.58)
    ax.add_patch(FancyArrowPatch((2.45, yt1), (3.55, yt2), arrowstyle="->", color="#dc2626", lw=2.0, mutation_scale=13))
    ax.add_patch(FancyArrowPatch((2.45, yb1), (3.55, yb2), arrowstyle="->", color="#dc2626", lw=2.0, mutation_scale=13))
    ax.text(3.0, 6.25, "P5 -> P5 同向平行!", fontsize=8.8, fontweight="bold", color="#b91c1c", ha="center")

    ax.text(7.5, 13.3, "[OK] 反向對位 (避開平行，拿滿 0.27)", fontsize=10, fontweight="bold", color="#15803d", ha="center")
    gt1 = draw_note(ax, 6.8, "G3", "bass", "#15803d", "up", stem_len=1.65, label="G3", label_dx=-0.55)
    gb1 = draw_note(ax, 6.8, "C3", "bass", "#15803d", "down", stem_len=1.65, label="C3", label_dx=-0.55)
    gt2 = draw_note(ax, 8.4, "F3", "bass", "#15803d", "up", stem_len=1.65, label="F3", label_dx=0.58)
    gb2 = draw_note(ax, 8.4, "D3", "bass", "#15803d", "down", stem_len=1.65, label="D3", label_dx=0.58)
    ax.add_patch(FancyArrowPatch((7.05, gt1), (8.15, gt2), arrowstyle="->", color="#16a34a", lw=2.0, mutation_scale=13))
    ax.add_patch(FancyArrowPatch((7.05, gb1), (8.15, gb2), arrowstyle="->", color="#16a34a", lw=2.0, mutation_scale=13))
    ax.text(7.6, 6.25, "P5 -> 3rd 反向進行", fontsize=8.8, fontweight="bold", color="#15803d", ha="center")

    ax = axes[1, 0]
    ax.set_facecolor("white")
    draw_grand_staff(ax, 0.2, 9.8)
    ax.plot([5.1, 5.1], [0.0, 11.5], color="#94a3b8", lw=1.3, ls="--")
    ax.set_title("3. 合法裝飾音與連結線 (Reward +0.040 / 個)", fontsize=11.5, fontweight="bold", color="#1e293b", pad=8)

    ax.text(5.0, 13.3, "[OK] Beat 1 -> Beat 2：經過音 E4-F4->G4 + Tenor 延音 (~)", fontsize=10, fontweight="bold", color="#15803d", ha="center")
    ax.text(3.1, -1.35, "Beat 1 (1拍)", fontsize=8.5, color="#475569", ha="center")
    ax.text(7.1, -1.35, "Beat 2 (1拍)", fontsize=8.5, color="#475569", ha="center")
    draw_note(ax, 2.5, "C5", "treble", "#334155", "up", stem_len=1.7, label="S: C5", label_dx=-0.88)
    draw_note(ax, 6.8, "B4", "treble", "#334155", "up", stem_len=1.7, label="S: B4", label_dx=0.88)
    ya1 = draw_note(ax, 2.5, "E4", "treble", "#15803d", "down", stem_len=1.8, label="E4", label_dx=-0.55)
    ya2 = draw_note(ax, 4.0, "F4", "treble", "#15803d", "down", stem_len=2.05, label="F4(過)", label_dx=0.72, label_dy=-0.15)
    ax.plot([2.5 - 0.18, 4.0 - 0.18], [ya1 - 1.8, ya2 - 2.05], color="#15803d", lw=3.6, zorder=5)
    draw_note(ax, 6.8, "G4", "treble", "#15803d", "down", stem_len=1.8, label="G4", label_dx=0.58)
    y_tie1 = draw_note(ax, 2.5, "G3", "bass", "#0284c7", "down", stem_len=1.7, label="T: G3", label_dx=-0.78)
    draw_note(ax, 6.8, "G3", "bass", "#0284c7", "down", stem_len=1.7, hollow=False, label="T: ~ (連結延音)", label_dx=1.18)
    ax.add_patch(Arc((4.65, y_tie1 + 0.55), width=3.9, height=1.15, theta1=10, theta2=170, color="#0284c7", lw=2.0))

    ax = axes[1, 1]
    ax.set_facecolor("white")
    draw_grand_staff(ax, 0.2, 9.8)
    ax.plot([5.1, 5.1], [0.0, 11.5], color="#94a3b8", lw=1.3, ls="--")
    ax.set_title("4. 非法反拍與作弊偵測 (Penalty -0.025 / 次)", fontsize=11.5, fontweight="bold", color="#1e293b", pad=8)

    ax.text(2.8, 13.3, "[BAD] 非法跳進掛留外音", fontsize=9.8, fontweight="bold", color="#b91c1c", ha="center")
    yb_a = draw_note(ax, 2.2, "E4", "treble", "#b91c1c", "up", stem_len=1.9, label="E4", label_dx=-0.55)
    yb_b = draw_note(ax, 3.7, "C5", "treble", "#b91c1c", "up", stem_len=1.6, accidental="#", label="C#5(!)", label_dx=0.72)
    ax.plot([2.2 + 0.18, 3.7 + 0.18], [yb_a + 1.9, yb_b + 1.6], color="#b91c1c", lw=3.6, zorder=5)
    ax.text(2.95, 5.65, "跳進 +9 半音 = Illegal NCT", fontsize=8.5, fontweight="bold", color="#b91c1c", ha="center")

    ax.text(7.5, 13.3, "[HACK] v2.1 假錯開 (~-同音高)", fontsize=9.8, fontweight="bold", color="#b45309", ha="center")
    ax.plot([6.85, 6.85], [7.5, 11.5], color="#cbd5e1", lw=1.0, ls=":")
    ax.text(6.05, -1.35, "Beat 1 (A4)", fontsize=8.2, color="#475569", ha="center")
    ax.text(8.25, -1.35, "Beat 2 (~-A4 兩八分)", fontsize=8.2, color="#475569", ha="center")
    yh1 = draw_note(ax, 5.95, "A4", "treble", "#b45309", "down", stem_len=1.7, hollow=False, label="A4", label_dx=-0.45)
    yh2 = draw_note(ax, 7.55, "A4", "treble", "#b45309", "down", stem_len=1.7, hollow=False, label="~", label_dy=0.75)
    yh3 = draw_note(ax, 8.85, "A4", "treble", "#b45309", "down", stem_len=1.7, hollow=False, label="-A4(!)", label_dx=0.65)
    ax.plot([7.55 - 0.18, 8.85 - 0.18], [yh2 - 1.7, yh3 - 1.7], color="#b45309", lw=3.6, zorder=5)
    ax.add_patch(Arc((6.75, yh1 + 0.48), width=1.45, height=0.85, theta1=10, theta2=170, color="#b45309", lw=1.8))
    ax.text(7.5, 5.65, "前拍與反拍同音高 -> 判定作弊!", fontsize=8.5, fontweight="bold", color="#b45309", ha="center")

    for ax_i in axes.flat:
        ax_i.set_xlim(0.0, 10.0)
        ax_i.set_ylim(-2.1, 14.5)
        ax_i.axis("off")

    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    out = ASSETS_DIR / "counterpoint_staff_intro.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#eff6ff",
    ec: str = "#2563eb",
    title_color: str = "#0f172a",
    fontsize: float = 11.5,
    sub_fontsize: float | None = None,
    lw: float = 2.0,
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.10,rounding_size=0.18",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    s_fs = sub_fontsize if sub_fontsize is not None else max(9.5, fontsize - 1.8)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.68, title, fontsize=fontsize, fontweight="bold", color=title_color, ha="center", va="center", zorder=4)
        ax.text(x + w / 2, y + h * 0.29, subtitle, fontsize=s_fs, fontweight="medium", color="#1e293b", ha="center", va="center", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, fontsize=fontsize, fontweight="bold", color=title_color, ha="center", va="center", zorder=4)


def build_sft_grpo_pipeline_figure() -> Path:
    fig, ax = plt.subplots(figsize=(11.2, 7.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.text(
        7.0,
        8.32,
        "SATB 兩階段訓練：先 SFT 冷啟動，再用人工規則 GRPO",
        fontsize=18.0,
        fontweight="bold",
        color="#0f172a",
        ha="center",
    )

    stage1_bg = FancyBboxPatch((0.20, 2.85), 5.35, 4.90, boxstyle="round,pad=0.10,rounding_size=0.22", fc="#f8fafc", ec="#64748b", lw=1.6, ls="--")
    stage2_bg = FancyBboxPatch((5.90, 2.65), 7.90, 5.10, boxstyle="round,pad=0.10,rounding_size=0.22", fc="#f0fdf4", ec="#16a34a", lw=1.8)
    ax.add_patch(stage1_bg)
    ax.add_patch(stage2_bg)

    ax.text(2.88, 7.42, "Stage 1：SFT 冷啟動", fontsize=15.5, fontweight="bold", color="#1e293b", ha="center")
    ax.text(9.85, 7.42, "Stage 2：GRPO 規則對齊", fontsize=15.5, fontweight="bold", color="#15803d", ha="center")

    _draw_box(ax, 0.38, 5.15, 2.25, 1.45, "Base LLM", "Qwen2.5-1.5B\nLoRA r=32", fc="#fefce8", ec="#ca8a04", fontsize=15.5, sub_fontsize=13.2)
    _draw_box(ax, 0.38, 3.20, 2.25, 1.45, "裝飾範本資料", "600首 + 90%\nPassing / Tie", fc="#eff6ff", ec="#3b82f6", fontsize=15.0, sub_fontsize=13.0)
    _draw_box(ax, 3.18, 4.12, 2.22, 1.55, r"SFT 模型 $\pi_{\mathrm{ref}}$", "學會 <satb>\n基本和聲格式", fc="#e0f2fe", ec="#0284c7", fontsize=15.2, sub_fontsize=13.0)

    ax.add_patch(FancyArrowPatch((2.75, 5.75), (3.10, 5.05), arrowstyle="->", color="#334155", lw=2.2, mutation_scale=15))
    ax.add_patch(FancyArrowPatch((2.75, 3.90), (3.10, 4.55), arrowstyle="->", color="#334155", lw=2.2, mutation_scale=15))
    ax.add_patch(FancyArrowPatch((5.52, 4.88), (6.05, 4.88), arrowstyle="->", color="#0f172a", lw=2.8, mutation_scale=17))

    _draw_box(ax, 6.12, 4.12, 2.02, 1.45, r"Policy $\pi_\theta$", "每首採樣\nG=4 組伴奏", fc="#fef3c7", ec="#d97706", fontsize=15.5, sub_fontsize=13.2)
    _draw_box(
        ax,
        8.55,
        4.65,
        2.78,
        1.52,
        "人工規則驗證器",
        "Rule-Based (非RM)\n和聲 + 對位 + 裝飾",
        fc="#fee2e2",
        ec="#dc2626",
        title_color="#991b1b",
        fontsize=15.2,
        sub_fontsize=13.0,
        lw=2.3,
    )
    _draw_box(ax, 8.55, 2.85, 2.78, 1.42, r"Ref 模型 $\pi_{\mathrm{ref}}$", r"凍結 SFT 權重" + "\n" + r"KL($\pi_\theta || \pi_{\mathrm{ref}}$)", fc="#e0f2fe", ec="#0284c7", fontsize=15.0, sub_fontsize=13.0)
    _draw_box(ax, 11.75, 4.12, 1.90, 1.45, "組內優勢", r"$(r_i - \mu)/\sigma$" + "\n更新 LoRA", fc="#dcfce7", ec="#16a34a", fontsize=15.0, sub_fontsize=13.0)

    ax.add_patch(FancyArrowPatch((8.25, 5.02), (8.46, 5.32), arrowstyle="->", color="#1e293b", lw=2.1, mutation_scale=14))
    ax.add_patch(FancyArrowPatch((8.25, 4.55), (8.46, 3.65), arrowstyle="->", color="#0284c7", lw=2.1, mutation_scale=14))
    ax.add_patch(FancyArrowPatch((11.43, 5.32), (11.66, 5.02), arrowstyle="->", color="#15803d", lw=2.1, mutation_scale=14))
    ax.add_patch(FancyArrowPatch((11.43, 3.62), (11.66, 4.55), arrowstyle="->", color="#0284c7", lw=2.1, mutation_scale=14))

    ax.add_patch(
        FancyArrowPatch(
            (12.70, 5.68),
            (7.12, 5.68),
            connectionstyle="arc3,rad=0.29",
            arrowstyle="->",
            color="#15803d",
            lw=2.5,
            mutation_scale=16,
            zorder=5,
        )
    )
    ax.text(
        9.90,
        6.92,
        r"Policy Gradient + PPO Clip + KL 更新 $\pi_\theta$",
        fontsize=13.8,
        fontweight="bold",
        color="#14532d",
        ha="center",
        zorder=6,
    )

    _draw_box(
        ax,
        0.20,
        0.22,
        13.60,
        2.15,
        "為何不用 Reward Model（RM），而用「人工規則驗證器」？",
        "1. 對話類 RLHF 因好壞難寫成公式，才需收集人類偏好 train RM。\n"
        "2. 四部和聲具備精確規則，寫成 Verifier 零誤差且計算僅毫秒級！\n"
        "3. Verifier 有漏洞會被鑽洞（v2.1）或躺平（v2.2），正是本 Lab 重點。",
        fc="#fff7ed",
        ec="#ea580c",
        title_color="#9a3412",
        fontsize=15.5,
        sub_fontsize=13.2,
        lw=2.2,
    )

    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.75)
    ax.axis("off")
    fig.tight_layout()
    out = ASSETS_DIR / "satb_sft_grpo_pipeline.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def build_grpo_clean_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(11.4, 6.0), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.text(0.25, 5.72, "GRPO", fontsize=24.5, fontweight="bold", color="#0f172a", ha="left")
    ax.text(
        1.98,
        5.72,
        "（免 Critic 模型，直接於同組輸出內做相對比較）",
        fontsize=15.0,
        fontweight="bold",
        color="#334155",
        ha="left",
    )

    _draw_box(ax, 0.25, 1.95, 1.05, 1.15, "$q$", "Prompt\nKey+S", fc="#ffffff", ec="#475569", fontsize=18.5, sub_fontsize=12.6)
    _draw_box(ax, 1.72, 1.85, 2.25, 1.35, "Policy Model", r"$\pi_\theta$ (Qwen+LoRA)", fc="#fef3c7", ec="#d97706", fontsize=16.0, sub_fontsize=13.0)

    grp_o = FancyBboxPatch((4.38, 0.68), 1.32, 3.30, boxstyle="round,pad=0.08,rounding_size=0.16", fc="#f1f5f9", ec="#94a3b8", lw=1.5)
    ax.add_patch(grp_o)
    for y_pos, lbl in [(3.30, r"$o_1$"), (2.40, r"$o_2$"), (0.92, r"$o_G$")]:
        _draw_box(ax, 4.60, y_pos, 0.88, 0.58, lbl, fc="#ffffff", ec="#334155", fontsize=18.5)
    ax.text(5.04, 1.90, "...", fontsize=20, fontweight="bold", color="#334155", ha="center", va="center")

    _draw_box(ax, 6.12, 2.65, 2.55, 1.25, "Reference", r"$\pi_{\mathrm{ref}}$ (凍結 SFT)", fc="#dbeafe", ec="#2563eb", fontsize=15.8, sub_fontsize=13.2)
    _draw_box(
        ax,
        6.12,
        0.88,
        2.55,
        1.42,
        "Rule Verifier",
        "人工對位和聲規則\n(取代 RM)",
        fc="#dcfce7",
        ec="#16a34a",
        title_color="#14532d",
        fontsize=15.8,
        sub_fontsize=13.0,
        lw=2.3,
    )

    grp_r = FancyBboxPatch((9.08, 0.68), 1.22, 3.30, boxstyle="round,pad=0.08,rounding_size=0.16", fc="#f1f5f9", ec="#94a3b8", lw=1.5)
    ax.add_patch(grp_r)
    for y_pos, lbl in [(3.30, r"$r_1$"), (2.40, r"$r_2$"), (0.92, r"$r_G$")]:
        _draw_box(ax, 9.28, y_pos, 0.82, 0.58, lbl, fc="#ffffff", ec="#334155", fontsize=18.5)
    ax.text(9.69, 1.90, "...", fontsize=20, fontweight="bold", color="#334155", ha="center", va="center")

    _draw_box(ax, 10.68, 1.85, 1.82, 1.35, "Group\nCompute", r"$(r_i-\mu)/\sigma$", fc="#f8fafc", ec="#475569", fontsize=15.0, sub_fontsize=13.2)

    grp_a = FancyBboxPatch((12.88, 0.68), 1.22, 3.30, boxstyle="round,pad=0.08,rounding_size=0.16", fc="#f1f5f9", ec="#94a3b8", lw=1.5)
    ax.add_patch(grp_a)
    for y_pos, lbl in [(3.30, r"$A_1$"), (2.40, r"$A_2$"), (0.92, r"$A_G$")]:
        _draw_box(ax, 13.08, y_pos, 0.82, 0.58, lbl, fc="#ffffff", ec="#16a34a", fontsize=18.5)
    ax.text(13.49, 1.90, "...", fontsize=20, fontweight="bold", color="#334155", ha="center", va="center")

    ax.add_patch(FancyArrowPatch((1.42, 2.52), (1.64, 2.52), arrowstyle="->", color="#0f172a", lw=2.2, mutation_scale=15))
    ax.add_patch(FancyArrowPatch((4.08, 2.52), (4.30, 2.52), arrowstyle="->", color="#0f172a", lw=2.2, mutation_scale=15))
    ax.add_patch(FancyArrowPatch((5.78, 2.65), (6.04, 3.22), arrowstyle="->", color="#2563eb", lw=2.0, mutation_scale=14))
    ax.add_patch(FancyArrowPatch((5.78, 2.22), (6.04, 1.58), arrowstyle="->", color="#16a34a", lw=2.0, mutation_scale=14))
    ax.add_patch(FancyArrowPatch((8.78, 1.58), (9.00, 2.02), arrowstyle="->", color="#16a34a", lw=2.0, mutation_scale=14))
    ax.add_patch(FancyArrowPatch((10.38, 2.50), (10.60, 2.50), arrowstyle="->", color="#0f172a", lw=2.2, mutation_scale=15))
    ax.add_patch(FancyArrowPatch((12.60, 2.50), (12.80, 2.50), arrowstyle="->", color="#16a34a", lw=2.2, mutation_scale=15))

    ax.add_patch(
        FancyArrowPatch(
            (7.40, 4.02),
            (3.25, 3.30),
            connectionstyle="arc3,rad=0.24",
            arrowstyle="->",
            color="#2563eb",
            lw=2.3,
            mutation_scale=16,
            zorder=5,
        )
    )
    ax.text(
        5.55,
        4.10,
        r"KL 約束 ($\beta = 0.04$)",
        fontsize=14.2,
        fontweight="bold",
        color="#1d4ed8",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
        zorder=6,
    )

    ax.add_patch(
        FancyArrowPatch(
            (13.49, 4.10),
            (2.55, 3.30),
            connectionstyle="arc3,rad=0.22",
            arrowstyle="->",
            color="#d97706",
            lw=2.5,
            mutation_scale=16,
            zorder=5,
        )
    )
    ax.text(9.05, 5.26, r"Policy Gradient + PPO Clipped Loss 更新 $\pi_\theta$", fontsize=14.6, fontweight="bold", color="#b45309", ha="center")

    ax.text(
        7.1,
        0.18,
        "出處：https://www.youtube.com/watch?v=HHmwrxxKnhY&t=1271s（將 RM 替換為人工規則驗證器）",
        fontsize=12.2,
        fontweight="bold",
        color="#1e293b",
        ha="center",
    )

    ax.set_xlim(0.05, 14.35)
    ax.set_ylim(0.0, 6.20)
    ax.axis("off")
    fig.tight_layout()
    out = ASSETS_DIR / "grpo_architecture_clean.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def build_reward_cliff_figure() -> Path:
    """Compare v2.0 parallel cliff vs v2.1+ smooth exponential decay."""
    viols = [0, 1, 2, 3, 4, 5, 6]
    v20_curve = [0.270, 0.135, 0.020, 0.020, 0.020, 0.020, 0.020]
    v21_curve = [round(0.14 + 0.13 * (0.76 ** k), 3) for k in viols]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    ax.axvspan(1.85, 6.2, color="#fee2e2", alpha=0.45, zorder=1)
    ax.plot(viols, v21_curve, marker="o", ms=8, lw=2.8, color="#16a34a", label=r"v2.1+ 平滑指數衰減 ($0.14 + 0.13 \times 0.76^{\mathrm{violations}}$)", zorder=4)
    ax.plot(viols, v20_curve, marker="s", ms=7.5, lw=2.6, ls="--", color="#dc2626", label="v2.0 平行五八度斷崖（>=2 次一律鎖死 0.02）", zorder=4)

    for x, y1, y2 in zip(viols, v21_curve, v20_curve):
        ax.text(x, y1 + 0.011, f"{y1:.3f}", fontsize=8.5, fontweight="bold", color="#15803d", ha="center")
        if x != 0:
            ax.text(x, y2 - 0.019, f"{y2:.2f}", fontsize=8.5, fontweight="bold", color="#b91c1c", ha="center")

    ax.annotate(
        "梯度 = 0 死區\n(犯 6 次跟犯 2 次同分！)",
        xy=(4.0, 0.022),
        xytext=(3.9, 0.088),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.8),
        zorder=5,
    )
    ax.annotate(
        "每少犯 1 次就有正向梯度\nGRPO 知道如何逐步改進！",
        xy=(2.0, v21_curve[2]),
        xytext=(4.35, 0.245),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#14532d",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdf4", ec="#16a34a", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.8),
        zorder=5,
    )

    ax.set_title("平行五/八度對位得分曲線：為何 v2.0 斷崖讓 GRPO 學不動？", fontsize=13.0, fontweight="bold", color="#0f172a", pad=34)
    ax.set_xlabel("整首樂曲犯的平行五/八度次數 (Parallel Violations)", fontsize=10.5, color="#334155")
    ax.set_ylabel("對位結構分數 (Structure Score)", fontsize=10.5, color="#334155")
    ax.set_xticks(viols)
    ax.set_xticklabels([f"{k} 次" for k in viols])
    ax.set_xlim(-0.25, 6.25)
    ax.set_ylim(-0.018, 0.315)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.2, frameon=True, facecolor="white")
    fig.tight_layout()
    out = ASSETS_DIR / "reward_cliff_curve.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def build_risk_aversion_figure() -> Path:
    """Compare v2.2 1:4.5 risk asymmetry (collapse) vs v2.3 risk-symmetric exploration."""
    fig, ax = plt.subplots(figsize=(13.6, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.text(6.8, 5.35, "為何 v2.2 補死漏洞後反而「零裝飾躺平」？比較 v2.2 vs v2.3 的期望值帳本", fontsize=13.5, fontweight="bold", color="#0f172a", ha="center")

    # Left half: v2.2 Risk Asymmetry
    v22_bg = FancyBboxPatch((0.25, 0.25), 7.6, 4.75, boxstyle="round,pad=0.10,rounding_size=0.22", fc="#fff1f2", ec="#e11d48", lw=1.6)
    ax.add_patch(v22_bg)
    ax.text(4.05, 4.72, "v2.2：風險報酬比 1 : 4.5（逼迫模型躺平）", fontsize=11.2, fontweight="bold", color="#9f1239", ha="center")

    _draw_box(ax, 0.55, 2.30, 2.15, 1.15, "這一拍要不要\n試著寫裝飾音？", fc="#ffffff", ec="#64748b", fontsize=9.8)
    _draw_box(ax, 3.35, 3.25, 4.2, 0.95, "選擇 A：躺平（只寫 ~ 或四分音符）", "直接白拿免費安全分 +0.080（風險 = 0）", fc="#fefce8", ec="#ca8a04", fontsize=9.6)
    _draw_box(ax, 3.35, 1.55, 1.85, 0.95, "選擇 B：\n嘗試裝飾音", fc="#eff6ff", ec="#3b82f6", fontsize=9.6)
    _draw_box(ax, 5.65, 2.15, 1.9, 0.78, "寫對：約 +0.022", fc="#dcfce7", ec="#16a34a", fontsize=9.4)
    _draw_box(ax, 5.65, 1.05, 1.9, 0.85, "失誤 1 音：-0.101", "沒收 +0.080 再扣分", fc="#fee2e2", ec="#dc2626", title_color="#991b1b", fontsize=9.2)

    ax.add_patch(FancyArrowPatch((2.80, 3.10), (3.26, 3.65), arrowstyle="->", color="#ca8a04", lw=1.8, mutation_scale=12))
    ax.add_patch(FancyArrowPatch((2.80, 2.60), (3.26, 2.05), arrowstyle="->", color="#3b82f6", lw=1.8, mutation_scale=12))
    ax.add_patch(FancyArrowPatch((5.30, 2.20), (5.56, 2.50), arrowstyle="->", color="#16a34a", lw=1.7, mutation_scale=11))
    ax.add_patch(FancyArrowPatch((5.30, 1.80), (5.56, 1.50), arrowstyle="->", color="#dc2626", lw=1.7, mutation_scale=11))

    ax.text(
        4.05,
        0.55,
        "結論：成功率必須 > 82% 才不會虧本 -> RL 算出「全寫 ~ 最穩」，裝飾暴跌剩 0.33 個！",
        fontsize=9.3,
        fontweight="bold",
        color="#9f1239",
        ha="center",
    )

    # Right half: v2.3 Risk Symmetry
    v23_bg = FancyBboxPatch((8.15, 0.25), 5.2, 4.75, boxstyle="round,pad=0.10,rounding_size=0.22", fc="#f0fdf4", ec="#16a34a", lw=1.6)
    ax.add_patch(v23_bg)
    ax.text(10.75, 4.72, "v2.3：移除免費分 ＋ 風險對稱", fontsize=11.2, fontweight="bold", color="#14532d", ha="center")

    _draw_box(ax, 8.45, 3.25, 4.6, 0.92, "移除「零裝飾免費 +0.080」", "躺平只寫 ~ 再也拿不到那 0.22 節奏裝飾分", fc="#ffffff", ec="#94a3b8", fontsize=9.6)
    _draw_box(ax, 8.45, 2.05, 2.15, 0.92, "寫對 1 個裝飾\n+0.040", fc="#dcfce7", ec="#16a34a", title_color="#14532d", fontsize=9.8)
    _draw_box(ax, 10.90, 2.05, 2.15, 0.92, "失誤 1 個反拍\n-0.025", fc="#ffedd5", ec="#ea580c", title_color="#9a3412", fontsize=9.8)
    _draw_box(ax, 8.45, 0.52, 4.6, 1.15, "只要成功率 p > 38.5% 期望值就為正！", "配合 90% 裝飾 SFT -> 裝飾躍升至 7.20 個\nBeat Gold DP 達到 96.67%（Total = 0.83）", fc="#dcfce7", ec="#15803d", title_color="#14532d", fontsize=9.5, lw=2.0)

    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.75)
    ax.axis("off")
    fig.tight_layout()
    out = ASSETS_DIR / "risk_aversion_tree.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        build_counterpoint_staff_figure,
        build_sft_grpo_pipeline_figure,
        build_grpo_clean_diagram,
        build_reward_cliff_figure,
        build_risk_aversion_figure,
    ):
        p = fn()
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
