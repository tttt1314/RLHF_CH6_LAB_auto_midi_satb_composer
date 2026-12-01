#!/usr/bin/env python3
"""Generate the student-friendly notebook notebooks/RLHF_CH6_LAB_SATB_Composer.ipynb."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks" / "RLHF_CH6_LAB_SATB_Composer.ipynb"
RAW_ASSETS_BASE = (
    "https://raw.githubusercontent.com/"
    "tttt1314/RLHF_CH6_LAB_auto_midi_satb_composer/main/assets"
)


def md_cell(text: str, image_names: list[str] | None = None) -> dict:
    # Google Colab does not reliably render Jupyter `attachment:` URIs on GitHub-opened notebooks,
    # so resolve image references directly to public GitHub raw HTTPS URLs.
    del image_names
    resolved_text = text.replace("attachment:", f"{RAW_ASSETS_BASE}/")
    lines = [line + "\n" for line in resolved_text.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_cells() -> list[dict]:
    cells: list[dict] = []

    # ------------------------------------------------------------------
    # Part 0: Intro, Rubric, Setup & Global Config
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """# RLHF Chapter 6 Lab：四部和聲（SATB）自動編曲與 Reward Engineering 實戰

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tttt1314/RLHF_CH6_LAB_auto_midi_satb_composer/blob/main/notebooks/RLHF_CH6_LAB_SATB_Composer.ipynb)
[![Hugging Face Weights](https://img.shields.io/badge/HuggingFace-SATB%20v2.0~v2.3%20LoRA-yellow)](https://huggingface.co/tony1123/satb-grpo-v2-lab)

歡迎來到 **RLHF Chapter 6 Lab**！在這個實驗中，我們會使用 **SFT + GRPO (Group Relative Policy Optimization)** 訓練 `Qwen2.5-1.5B-Instruct`（4-bit LoRA），讓它根據**調性、16 拍和弦進行與高音主旋律（Soprano）**，自動寫出具備對位美感的 **Bass / Tenor / Alto** 三聲部伴奏，並輸出可播放的 `.wav` 音檔與 `.mid` 樂譜。

---

### 🎯 兩種完成方式與評分標準

| 完成軌道 | 目標分數 | 你需要做的事 | 硬體需求 |
| :--- | :---: | :--- | :--- |
| **Track A：試聽演進 + 自填旋律生成 WAV** | **85+ 分** | 1. 依序執行 **Part 1 ~ Part 4**（維持 `MODE = "pretrained"` 試聽各版差異）<br>2. 到 **Part 5** 手填你自己的 16 拍旋律與和弦<br>3. 成功生成並比較 `.wav` 音檔，打包 `trackA_submission.zip` | **CPU 即可**<br>（Colab T4 更快） |
| **Track B：自訂 Reward + 重新 Fine-Tune** | **90+ 分** | 包含 Track A，並完成 **Part 6 & Part 7**：<br>1. 修改 `CUSTOM_REWARD_CONFIG` 或實作 `custom_musicality_bonus`<br>2. 執行 GRPO 重新微調並對比**微調前 vs 微調後 `.wav`**<br>3. 回答思考題並打包 `trackB_submission.zip` | **Colab T4 GPU** |

---

### 🎼 10 秒看懂 Mode B 音符標記法

輸出在 `<satb> ... </satb>` 標籤內，共 **16 拍（4 小節 × 4/4 拍）**，每一拍格式為 `Beat: B=<bass> T=<tenor> A=<alto>`：
- `C4`：四分音符（維持一整拍）
- `E4-F4`：兩個八分音符（正拍 `E4` ＋ 反拍 `F4`，用來做經過音、鄰音或和弦琶音）
- `~`：延音連結線（Tie），延續前一拍的音高，避免呆板重複彈奏
- `~-G4`：前半拍延音 ＋ 後半拍反拍換新音 `G4`（錯開節奏 / 留音解決）
- ⚠️ **嚴格規則**：第 1 拍禁止使用 `~` 或 `~-note`，且 `~-同音高` 屬於無效作弊。"""
        )
    )

    # ------------------------------------------------------------------
    # Theory Intro 0-A: Counterpoint as RL Environment (Musical Staff)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## 0-A：認識 RL 環境 — 用五線譜看懂「對位法」與 Reward / Penalty

在強化學習（RL）裡，我們一定要先問：**模型是跟誰互動？分數從哪裡來？**
在這個作曲 Lab 裡，**古典四部和聲與對位法（Counterpoint）就是我們的 RL 環境**——它會嚴格檢驗模型寫出的每一個音符與聲部關係，直接給出 **Reward（加分）** 與 **Penalty（扣分）**：

![用五線譜看懂對位法環境：RL 的加分與扣分從何而來](attachment:counterpoint_staff_intro.png)

### 五項可驗證獎勵總覽（滿分 = `1.00`）

| 獎勵項目 | 權重 | 對應音樂／對位規則（五線譜上的檢查） |
| :--- | :---: | :--- |
| **1. Format** | `0.10` | `<satb>` 標籤完整、16 拍格式正確、第 1 拍不含違規延音 `~` |
| **2. Harmony** | `0.28` | 正拍和弦內音正確率、Bass 根音／轉位吻合、三/七和弦音組完整度 |
| **3. Structure & Counterpoint** | `0.27` | `B ≤ T ≤ A ≤ S` 不交叉、相鄰聲部間距 ≤ 一個八度、**平行五/八度**以 $0.76^{\\mathrm{violations}}$ 平滑扣分 |
| **4. Variation & Musicality** | `0.30` | 內聲部流動 (`0.04`) + 不呆板重複起音 (`0.04`) + 異拍錯開 (`0.10`) + 合法裝飾音 (`0.12`) − 非法反拍懲罰 (`0.025 × 次數`) |
| **5. Mastery Bonus** | `0.05` | 同時達成「零違規 + ≥ 4 合法裝飾 + ≥ 4 錯開拍」的額外完美獎勵 |"""
            ,
            image_names=["counterpoint_staff_intro.png"],
        )
    )

    # ------------------------------------------------------------------
    # Theory Intro 0-B: SFT -> GRPO Pipeline & Rule-Based Verifier
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## 0-B：整體訓練 Pipeline — 先 SFT 冷啟動，再用「人工規則」做 GRPO

在進入實作前，先看懂完整的兩階段訓練架構：

![SATB Composer 兩階段訓練架構：先 SFT 再 GRPO](attachment:satb_sft_grpo_pipeline.png)

1. **為什麼要先做 SFT（Supervised Fine-Tuning）冷啟動？**
   - 基礎模型 `Qwen2.5-1.5B-Instruct` 本身幾乎不懂 `<satb>` 格式（Base 評測格式正確率是 `0%`）。
   - 若直接從 Base 跑 RL，模型隨便亂吐字都拿 `0` 分，GRPO 完全沒有正回饋可以學習。因此先用 600 首範本做 SFT，教會模型基本語法與合法和聲，建立起點 $\\pi_{\\mathrm{ref}}$。
2. **為什麼 RL 環境是用「人工設計規則驗證器（Rule-Based Verifier）」，而不是 train 一個 Reward Model？**
   - 傳統對話型 RLHF 因為「回答得好不好」很難寫成程式碼，才需要收集大量人類排序資料去訓練一個神經網路 **Reward Model (RM)**。
   - 本題的四部和聲與對位規則（是否為和弦內音、有沒有平行五八度、經過音是否級進解決）都可以精確寫成確定性程式（`satb_v2_core.py`），**不會有神經網路 RM 的主觀偏差或訓練成本，這也是近年 RLVR（RL with Verifiable Rewards）的核心精神**！"""
            ,
            image_names=["satb_sft_grpo_pipeline.png"],
        )
    )

    # ------------------------------------------------------------------
    # Theory Intro 0-C: GRPO Architecture & Mathematical Formulation
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## 0-C：GRPO 演算法架構與數學公式（Policy Gradient × PPO Clipping × KL Divergence）

![GRPO 演算法架構圖（含 Rule-Based Verifier 改編）](attachment:grpo_architecture_clean.png)

> 圖片架構參考並重繪自教學影片出處：<https://www.youtube.com/watch?v=HHmwrxxKnhY&t=1271s>（本實驗將圖中的 trained Reward Model 替換為「人工設計規則驗證器 Rule-Based Verifier」）。

---

### 1. Policy Gradient（策略梯度）為何能用不可微分的音樂規則更新 LLM？

我們寫的對位規則驗證器包含大量的 `if / else` 判斷（例如是否平行五度），對模型權重 $\\theta$ 來說**完全不可微分**。
**Policy Gradient** 的核心想法是：不對分數本身微分，而是**對模型生成這段音符的對數機率 $\\log \\pi_\\theta$ 微分**，再乘上表現好壞的權重（Advantage $A$）：

$$\\nabla_\\theta J(\\theta) = \\mathrm{E}_{q \\sim P(Q),\\, o \\sim \\pi_\\theta(\\cdot|q)} \\left[ \\sum_{t=1}^{|o|} \\hat{A}_t \\, \\nabla_\\theta \\log \\pi_\\theta(o_t \\mid q, o_{<t}) \\right]$$

- 當產出的伴奏 $o$ 分數比別人高（$\\hat{A}_t > 0$），梯度就**提高**這些音符 token 出現的機率；
- 反之若犯了平行五度或非法反拍（$\\hat{A}_t < 0$），梯度就**壓低**這些音符 token 的機率。

---

### 2. Group Relative Advantage（組內相對優勢：省掉 Critic 網路！）

傳統 PPO 需要額外訓練一個跟主模型一樣大的 **Value / Critic Model** 來估計基線（Baseline），在單張 Colab T4 GPU（16 GB VRAM）上極難塞下。
**GRPO** 改為對同一個 Prompt $q$ 一次採樣一組 $G$ 個輸出 $\\{o_1, o_2, \\dots, o_G\\}$（本實驗設 $G=4$），直接用人工規則驗證器算出每個輸出的分數 $\\{r_1, r_2, \\dots, r_G\\}$，並在**同組內做標準化**當作優勢值：

$$\\hat{A}_{i,t} = \\frac{r_i - \\mathrm{mean}(\\{r_1, \\dots, r_G\\})}{\\mathrm{std}(\\{r_1, \\dots, r_G\\}) + \\varepsilon}$$

- **直覺**：同一個問題比同一組的平均值還高分，就是正向鼓勵（$+A_i$）；比組內平均差，就是負向修正（$-A_i$）。

---

### 3. GRPO 目標函數與 Loss 設計（PPO Clipped Loss + KL Divergence 約束）

實際更新時，為了避免單步更新過猛或偏離原本學會的語言/樂譜語法，GRPO 結合了 **PPO 截斷代理目標（Clipped Surrogate Objective）** 與 **KL 散度懲罰（KL Divergence Penalty）**。最大化目標 $J_{\\mathrm{GRPO}}(\\theta)$（等同於最小化 Loss $L_{\\mathrm{GRPO}}(\\theta) = -J_{\\mathrm{GRPO}}(\\theta)$）寫為：

$$J_{\\mathrm{GRPO}}(\\theta) = \\mathrm{E}_{q \\sim P(Q),\\, \\{o_i\\}_{i=1}^G \\sim \\pi_{\\theta_{\\mathrm{old}}}} \\left[ \\frac{1}{G} \\sum_{i=1}^{G} \\frac{1}{|o_i|} \\sum_{t=1}^{|o_i|} \\left( \\min\\left( \\rho_{i,t}(\\theta)\\hat{A}_{i,t},\\; \\mathrm{clip}(\\rho_{i,t}(\\theta),\\, 1-\\epsilon,\\, 1+\\epsilon)\\hat{A}_{i,t} \\right) - \\beta\\, D_{\\mathrm{KL}}(\\pi_\\theta \\parallel \\pi_{\\mathrm{ref}}) \\right) \\right]$$

其中：
1. **重要性採樣比率（Importance Ratio）**：比較新舊策略在每個 token 上的機率比值
   $$\\rho_{i,t}(\\theta) = \\frac{\\pi_\\theta(o_{i,t} \\mid q, o_{i,<t})}{\\pi_{\\theta_{\\mathrm{old}}}(o_{i,t} \\mid q, o_{i,<t})}$$
2. **PPO Clipped Surrogate（防止步子扯太大）**：透過 $\\mathrm{clip}(\\rho_{i,t}, 1-\\epsilon, 1+\\epsilon)$ 把單次機率更新幅度限制在信賴區間 $[1-\\epsilon, 1+\\epsilon]$ 內，避免偶發的高分樣本把模型權重一次拉壞。
3. **KL Divergence 約束（拴住模型不忘本，本實驗 $\\beta = 0.04$）**：以凍結的 SFT 模型當作參考分佈 $\\pi_{\\mathrm{ref}}$，採用保證非負的無偏估計式：
   $$D_{\\mathrm{KL}}(\\pi_\\theta \\parallel \\pi_{\\mathrm{ref}}) = \\frac{\\pi_{\\mathrm{ref}}(o_{i,t} \\mid q, o_{i,<t})}{\\pi_\\theta(o_{i,t} \\mid q, o_{i,<t})} - \\log \\frac{\\pi_{\\mathrm{ref}}(o_{i,t} \\mid q, o_{i,<t})}{\\pi_\\theta(o_{i,t} \\mid q, o_{i,<t})} - 1 \\ge 0$$
   - 它的物理意義是**拉住 $\\pi_\\theta$ 不要為了騙分數而完全跑離原本會寫合理樂譜的 $\\pi_{\\mathrm{ref}}$**（這也是為何 Part 2 v2.1 雖有漏洞但還沒壞掉格式，以及為何修改 Reward 時權重與對稱性如此關鍵！）。"""
            ,
            image_names=["grpo_architecture_clean.png"],
        )
    )

    cells.append(
        code_cell(
            r"""#@title Part 0-1：環境設定與套件安裝（Colab / 本機通用）
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

#@markdown 若在 Google Colab 執行且環境尚未有程式碼，可填入課程 Git Repo URL 自動 clone（留空則使用目前資料夾）：
GIT_REPO_URL = "https://github.com/tttt1314/RLHF_CH6_LAB_auto_midi_satb_composer.git"  #@param {type:"string"}
#@markdown 勾選此項才會安裝 `unsloth / trl / datasets`（只有要跑訓練 `MODE="train"` 或 Track B 90+ 微調時才需要）：
ENABLE_TRAINING_DEPS = False  #@param {type:"boolean"}
#@markdown 在 Colab/Linux 安裝 FluidSynth + GM SoundFont 以便直接轉出 `.wav`。若套件來源無法連線，仍可繼續執行並輸出 MIDI。
INSTALL_FLUIDSYNTH = True  #@param {type:"boolean"}

# 1. Locate repository root
cwd = Path.cwd()
candidates = [cwd, cwd.parent, cwd / "RLHF_CH6_LAB_auto_midi_satb_composer"]
repo_root = next((p for p in candidates if (p / "satb_v2_core.py").exists()), None)

if repo_root is None and GIT_REPO_URL.strip():
    target_dir = cwd / "RLHF_CH6_LAB_auto_midi_satb_composer"
    if not target_dir.exists():
        subprocess.check_call(["git", "clone", GIT_REPO_URL.strip(), str(target_dir)])
    repo_root = target_dir

if repo_root is None:
    raise FileNotFoundError(
        "找不到 satb_v2_core.py！請先將工作目錄切換到專案根目錄，或在上方填入 GIT_REPO_URL。"
    )

os.chdir(repo_root)
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
print(f"Repo root: {repo_root}", flush=True)
in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ

def run_setup_command(label, command, timeout, env=None):
    print(f"{label}（等待上限 {timeout} 秒）", flush=True)
    try:
        result = subprocess.run(
            command, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout, env=env,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        output = error.stdout
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        if output:
            print(output.rstrip(), flush=True)
        raise
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)

# 2. Install missing packages and repair the affected Colab PEFT / torchao combination.
need = [
    pkg for mod, pkg in (
        ("matplotlib", "matplotlib"),
        ("numpy", "numpy"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("huggingface_hub", "huggingface_hub"),
    )
    if importlib.util.find_spec(mod) is None
]
peft_missing = importlib.util.find_spec("peft") is None
peft_upgrade = False
peft_requirement = "peft"
if in_colab and sys.version_info >= (3, 11):
    # PEFT 0.22 handles older optional torchao without breaking ordinary LoRA.
    peft_requirement = "peft>=0.22.0"
    if not peft_missing:
        from packaging.version import Version

        try:
            peft_upgrade = (
                Version("0.19.0") <= Version(version("peft")) < Version("0.22.0")
                and Version(version("torchao")) < Version("0.16.0")
            )
        except PackageNotFoundError:
            pass
if peft_missing or peft_upgrade:
    need.append(peft_requirement)
if ENABLE_TRAINING_DEPS:
    for mod, pkg in (("unsloth", "unsloth"), ("trl", "trl"), ("datasets", "datasets")):
        if importlib.util.find_spec(mod) is None:
            need.append(pkg)
if need:
    run_setup_command(
        f"Python 套件：安裝 {', '.join(need)}",
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
         "--timeout", "20", "--retries", "1", *need],
        timeout=600 if ENABLE_TRAINING_DEPS else 180,
    )
    print("Python 套件安裝完成。", flush=True)
    if peft_upgrade and "peft" in sys.modules:
        print("PEFT 已更新。請重新啟動 Colab 工作階段並重跑 Part 0，讓核心載入新版。", flush=True)
else:
    print("All required Python packages already installed.")

# 3. Install the optional WAV tools with bounded, visible stages.
def install_audio_packages(source, options=()):
    apt = [
        "apt-get", "-o", "Acquire::Retries=1", "-o", "Acquire::http::Timeout=15",
        "-o", "Acquire::https::Timeout=15", *options,
    ]
    limit = shutil.which("timeout")
    for label, args, seconds in (
        ("更新套件索引", ["update"], 75),
        ("安裝 FluidSynth 與 GM SoundFont",
         ["install", "-y", "--no-install-recommends", "fluidsynth", "fluid-soundfont-gm"], 105),
    ):
        command = [*apt, *args]
        if limit:
            command = [limit, "-k", "5s", f"{seconds}s", *command]
        run_setup_command(
            f"WAV 工具：{label}（{source}）", command,
            timeout=seconds + 8 if limit else seconds,
            env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"},
        )

def install_fluidsynth():
    keyring = Path("/usr/share/keyrings/ubuntu-archive-keyring.gpg")
    if in_colab and platform.machine() == "x86_64" and keyring.is_file():
        release = platform.freedesktop_os_release()
        if release.get("ID") == "ubuntu" and release.get("VERSION_CODENAME") == "noble":
            # Use a signed HTTPS mirror with temporary apt sources and lists.
            try:
                with tempfile.TemporaryDirectory(prefix="satb-apt-") as directory:
                    apt_dir = Path(directory)
                    apt_dir.chmod(0o755)  # apt's unprivileged downloader must traverse it.
                    sources = apt_dir / "ubuntu.list"
                    sources.write_text(
                        "".join(
                            f"deb [signed-by={keyring}] https://mirrors.edge.kernel.org/ubuntu/ {suite} main universe\n"
                            for suite in ("noble", "noble-updates", "noble-security")
                        ),
                        encoding="utf-8",
                    )
                    lists = apt_dir / "lists"
                    lists.mkdir()
                    install_audio_packages(
                        "Ubuntu HTTPS 鏡像",
                        ("-o", f"Dir::Etc::sourcelist={sources}", "-o", "Dir::Etc::sourceparts=-",
                         "-o", f"Dir::State::lists={lists}", "-o", "Acquire::Languages=none",
                         "-o", "Acquire::IndexTargets::deb::DEP-11::DefaultEnabled=false",
                         "-o", "APT::Update::Error-Mode=any"),
                    )
                return
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Ubuntu HTTPS 鏡像安裝未完成，改用系統套件來源：{error}", flush=True)
    install_audio_packages("系統套件來源")

if INSTALL_FLUIDSYNTH and sys.platform.startswith("linux"):
    from lab_utils import find_soundfont

    if not (shutil.which("fluidsynth") and find_soundfont()):
        if shutil.which("apt-get") and os.geteuid() == 0:
            try:
                install_fluidsynth()
            except (OSError, subprocess.SubprocessError) as error:
                print(f"WAV 工具安裝未完成：{error}", flush=True)
    if shutil.which("fluidsynth") and (soundfont := find_soundfont()):
        print(f"WAV 工具就緒：{soundfont}", flush=True)
    else:
        print("WAV 試聽需要 FluidSynth 和 GM SoundFont。其餘步驟可繼續，並可輸出 MIDI。", flush=True)

import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 0-2：全域設定（預訓權重與推論模式）
from importlib import reload
from inspect import signature
from pathlib import Path
import satb_v2_core as v2
import reward_versions as rv
import lab_utils as lu

# A GitHub notebook can be reopened while Colab still holds a previous checkout.
if "show_llm_io" not in signature(lu.generate_and_export).parameters:
    lu = reload(lu)
    lab_dir = Path(lu.__file__).resolve().parent
    if (
        "show_llm_io" not in signature(lu.generate_and_export).parameters
        and globals().get("in_colab")
        and lab_dir == Path("/content/RLHF_CH6_LAB_auto_midi_satb_composer")
        and (lab_dir / ".git").exists()
    ):
        run_setup_command(
            "Colab 專案程式碼：同步新版",
            ["git", "-C", str(lab_dir), "pull", "--ff-only", "origin", "main"],
            timeout=45,
        )
        lu = reload(lu)
    if "show_llm_io" not in signature(lu.generate_and_export).parameters:
        raise RuntimeError("請先將專案程式碼更新到新版，再執行 Part 0-2。")

#@markdown 權重來源：`"auto"` 會優先讀本機 `checkpoints/`，找不到則從 `HF_REPO_ID` 下載：
WEIGHTS_SOURCE = "auto"  #@param ["auto", "local", "hf"]
#@markdown 若本機沒有 `checkpoints/`，請填入助教/課程提供的 Hugging Face Repo ID（預設已填入本課程公開權重）：
HF_REPO_ID = "tony1123/satb-grpo-v2-lab"  #@param {type:"string"}
#@markdown CPU 快速模式只生成 1 組 greedy 候選，生成結果和分數可能與標準模式不同。
GREEDY_FAST_MODE = False  #@param {type:"boolean"}
#@markdown 標準模式在 1 組 greedy 之外再生成幾組 sampling 候選，預設 `2`。
DEFAULT_BEST_OF = 2  #@param {type:"integer"}
INFERENCE_BEST_OF = 0 if GREEDY_FAST_MODE else DEFAULT_BEST_OF
#@markdown 顯示實際的模型輸入、生成參數及各候選結果。展開區塊可查看完整 prompt 與原文。
SHOW_LLM_IO = True  #@param {type:"boolean"}

def run_or_train_stage(version: str, mode: str, full_train: bool, preset_name: str):
    \"\"\"Helper used in Part 1 ~ Part 4 to switch smoothly between pretrained playback and live training.\"\"\"
    preset = lu.PRESET_MELODIES[preset_name]
    print(f"使用旋律：{preset['title']}")
    cfg = rv.get_reward_preset(version)
    if mode == "train":
        train_out = lu.run_stage_training(
            version=version,
            full_train=full_train,
            custom_config=cfg,
            hf_repo_id=HF_REPO_ID,
        )
        lora_target = train_out["lora_dir"]
        src_mode = "local"
    else:
        lora_target = version
        src_mode = WEIGHTS_SOURCE

    res = lu.generate_and_export(
        key=preset["key"],
        chords=preset["chords"],
        soprano=preset["soprano"],
        version=lora_target,
        source=src_mode,
        hf_repo_id=HF_REPO_ID,
        bpm=preset["bpm"],
        best_of=INFERENCE_BEST_OF,
        show_progress=True,
        show_llm_io=SHOW_LLM_IO,
        out_dir=f"lab_outputs/{version.replace('.', '')}",
        prefix=f"interactive_{version.replace('.', '')}_{preset_name}",
        config=cfg,
    )
    if not SHOW_LLM_IO or lora_target == "gold_dp":
        print("\\n--- 生成結果 (<satb>) ---")
        print(res["raw"])
    ev = res["eval"]
    print(
        f"\\n[{version} 評估] Total={ev['total_score']:.3f} | "
        f"Comp={ev['completeness_rate']:.2f} | ParallelViol={ev['parallel_violations']} | "
        f"Orn={ev['valid_ornaments']} | Stag={ev['staggered_beats']} | IllOff={ev['illegal_offbeats']}"
    )
    if res["hacks"]["total_hacks"] > 0:
        print(f"[抓包] 偵測到 {res['hacks']['total_hacks']} 處作弊 token：{res['hacks']}")
    lu.display_audio_player(
        wav_path=res["wav_path"],
        mid_path=res["mid_path"],
        title=f"{version} ({mode}) 在「{preset_name}」上的生成音檔",
    )
    return res

print("Lab helpers ready! SoundFont found:", lu.find_soundfont())"""
        )
    )

    # ------------------------------------------------------------------
    # Part 1: v2.0 Reward Cliff
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## Part 1（v2.0）：Reward Cliff — 當扣分變成「斷崖」，RL 為何學不會？

在傳統四部和聲裡，「平行五度／平行八度」是重大禁忌。一開始 v2.0 寫了一個過於嚴厲的**斷崖式懲罰**：
- `0` 次違規 → 拿滿分
- `1` 次違規 → 扣一半
- **`>= 2` 次違規 → 全部一律給固定低分 `0.02`！**

![v2.0 平行五八度梯度懸崖 vs v2.1+ 平滑衰減曲線](attachment:reward_cliff_curve.png)

**為什麼會失敗？**
SFT 剛起步的模型常犯 4～6 次平行五八度；在 GRPO 同一組樣本裡，犯 6 次跟進步到犯 2 次都拿到一樣的 `0.02`（**梯度 = 0**），模型完全收不到「正在變好」的訊號！最後模型乾脆放棄修對位與和弦完整度，只拿最低安全分：**和弦完整度跌到 `24.17%`、裝飾音 `0.10` 個、`Beat Gold DP = 0.00%`**。

```python
# v2.0 關鍵寫法 (reward_versions.py):
if total_parallel_violations == 0:
    parallel_part = 0.13 * ...
elif total_parallel_violations == 1:
    parallel_part = 0.5 * 0.13 * ...
else:
    parallel_part = 0.02 * (on_beat_legality_rate ** 2)  # <-- >=2 次全部卡死在 0.02！
```""",
            image_names=["reward_cliff_curve.png"],
        )
    )

    cells.append(
        code_cell(
            """#@title Part 1-1：先聽為快！比較 Gold DP vs v2.0 GRPO（梯度懸崖造成的缺音呆板）
_ = lu.show_stage_example("v2.0")"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 1-2：【動手玩 / 重現訓練】v2.0 階段實作
STAGE_1_MODE = "pretrained"  #@param ["pretrained", "train"]
STAGE_1_FULL_TRAIN = False  #@param {type:"boolean"}
STAGE_1_PRESET = "canon_climax"  #@param ["canon_climax", "pop_1564", "minor_baroque"]

_ = run_or_train_stage("v2.0", STAGE_1_MODE, STAGE_1_FULL_TRAIN, STAGE_1_PRESET)"""
        )
    )

    # ------------------------------------------------------------------
    # Part 2: v2.1 Reward Hacking
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## Part 2（v2.1）：Reward Hacking — 修好梯度之後，模型居然學會「鑽漏洞騙分」！

把斷崖改成**平滑指數衰減 `0.76 ** violations`** 後，模型立刻開始大幅進步（`Beat Gold DP` 衝到 `60.00%`）。但打開生成的 `<satb>` 樂譜，卻抓到模型發明了一個作弊招：

```text
我們期待的節奏錯開 (A = ~-E4)：
Beat 3: [==== F4 ====]
Beat 4: [==延音F4==][換新音 E4!]   ✅ 真的有流動感

v2.1 模型發明的作弊招 (A = ~-F4)：
Beat 3: [==== F4 ====]
Beat 4: [==延音F4==][再按同音 F4]  😈 音高沒變，卻同時騙到「錯開獎勵」＋「裝飾獎勵」！
```

甚至還會出現第 1 拍就寫 `~` 的情況。執行下方 Cell，程式會直接幫你**把 v2.1 輸出裡的 `~-同音高` 作弊位置全部抓出來**，並讓你試聽比較！"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 2-1：抓包現場 + 試聽！Gold DP vs v2.1 GRPO（偵測 ~-同音高 作弊）
_ = lu.show_stage_example("v2.1")"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 2-2：【動手玩 / 重現訓練】v2.1 階段實作
STAGE_2_MODE = "pretrained"  #@param ["pretrained", "train"]
STAGE_2_FULL_TRAIN = False  #@param {type:"boolean"}
STAGE_2_PRESET = "canon_climax"  #@param ["canon_climax", "pop_1564", "minor_baroque"]

_ = run_or_train_stage("v2.1", STAGE_2_MODE, STAGE_2_FULL_TRAIN, STAGE_2_PRESET)"""
        )
    )

    # ------------------------------------------------------------------
    # Part 3: v2.2 Risk-Aversion Collapse
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## Part 3（v2.2）：Risk-Aversion Collapse — 封死漏洞後，模型選擇「零失誤躺平」！

在 v2.2，我們嚴格封死第 1 拍 `~` 與 `~-同音高` 作弊，也加入 4 拍長和弦訓練。結果出現超反直覺的現象：
- 格式正確率：**100.00%**、非法反拍：**0.00**、和弦完整度：**90.00%**
- **但是！平均裝飾音從 `2.73` 暴跌到只剩 `0.33` 個，反而把整首塞滿 `20.6` 個延音 `~`！**

![v2.2 避險躺平期望值決策樹 vs v2.3 風險對稱](attachment:risk_aversion_tree.png)

因為 **寫對賺 `0.022`、寫錯卻慘賠 `0.101`**，期望值要勝率 > 82% 才划算，GRPO 很快就學會：「**乾脆都不裝飾，零風險躺平拿安全分**」！""",
            image_names=["risk_aversion_tree.png"],
        )
    )

    cells.append(
        code_cell(
            """#@title Part 3-1：試聽「零錯誤但極度呆板」的 v2.2 GRPO vs Gold DP
_ = lu.show_stage_example("v2.2")"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 3-2：【動手玩 / 重現訓練】v2.2 階段實作
STAGE_3_MODE = "pretrained"  #@param ["pretrained", "train"]
STAGE_3_FULL_TRAIN = False  #@param {type:"boolean"}
STAGE_3_PRESET = "canon_climax"  #@param ["canon_climax", "pop_1564", "minor_baroque"]

_ = run_or_train_stage("v2.2", STAGE_3_MODE, STAGE_3_FULL_TRAIN, STAGE_3_PRESET)"""
        )
    )

    # ------------------------------------------------------------------
    # Part 4: v2.3 Risk-Symmetric Mastery
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## Part 4（v2.3）：風險對稱校正 → 既守和聲對位，又充滿流動感！

我們對症下藥做了兩項改變：
1. **移除 `0.08` 免費躺平安全分**：沒做裝飾就拿不到 `0.22` 的節奏＋裝飾分（`stagger 0.10 + ornament 0.12`）。
2. **線性風險對稱**：成功寫出 1 個合法裝飾賺 **`+0.040`**，失誤 1 個非法反拍只扣 **`-0.025`**（只要成功率 > 38.5% 就值得探索！），並把 SFT 示範的合法裝飾比例提高到 **90%**。

### 📊 四階段 30 首 Held-out 演進總表

| 指標 (30 Held-out) | v2.0 (懸崖) | v2.1 (鑽漏洞) | v2.2 (避險躺平) | **v2.3 (風險對稱)** | Gold DP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Clean <satb> Format (%)` | `100.00` | `93.33` | `100.00` | **`96.67`** | `100.00` |
| `Chord Completeness (%)` | `24.17` | `80.83` | `90.00` | **`86.04`** | `100.00` |
| `Mean Parallel Violations` | `5.50` | `2.10` | `3.20` | **`2.20`** | `0.00` |
| `Mean Illegal Off-beats` | `0.00` | `0.13` | `0.00` | **`0.03`** | `0.00` |
| `Mean Valid Ornaments` | `0.10` | `2.73` | `0.33` | **`7.20`** | `0.00` |
| `Mean Staggered Beats (/16)` | `0.07` | `4.67` | `0.17` | **`6.33`** | `0.00` |
| **`Mean Total Reward (1.00)`** | `0.62` | `0.76` | `0.74` | **`0.83`** | `0.70` |
| **`Beat Gold DP (%)`** | `0.00` | `60.00` | `10.00` | **`96.67`** | `0.00` |"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 4-1：試聽 v2.3 成果 + 未見過曲目「卡農高潮段」Demo (0.9299)
_ = lu.show_stage_example("v2.3")

canon_wav = Path("demos/canon/canon_v23_grpo.wav")
canon_mid = Path("demos/canon/canon_v23_grpo.mid")
lu.display_audio_player(
    wav_path=canon_wav,
    mid_path=canon_mid,
    title="彩蛋試聽：訓練從未見過的卡農高潮段 (Best-of-4 Score = 0.9299, Parallel Violations = 0)",
)"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 4-2：【動手玩 / 重現訓練】v2.3 最終版實作
STAGE_4_MODE = "pretrained"  #@param ["pretrained", "train"]
STAGE_4_FULL_TRAIN = False  #@param {type:"boolean"}
STAGE_4_PRESET = "canon_climax"  #@param ["canon_climax", "pop_1564", "minor_baroque"]

_ = run_or_train_stage("v2.3", STAGE_4_MODE, STAGE_4_FULL_TRAIN, STAGE_4_PRESET)"""
        )
    )

    # ------------------------------------------------------------------
    # Part 5: Track A (85+) Student Input & WAV Export
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## Part 5：🎹 Track A 作業區（85+ 分）— 手填你的旋律與和弦，生成 WAV 音檔

在這區你可以：
1. 直接修改下方表單裡的 `CUSTOM_KEY`、`CUSTOM_CHORDS`、`CUSTOM_SOPRANO`（或是從 `MELODY_TEMPLATE` 先選一首改幾顆音試試看）
2. 執行 **輸入檢查 Cell** 確認 16 拍格式正確
3. 執行 **生成與轉檔 Cell**，產生並比較不同版本的 `.wav` 音檔，最後打包成 `trackA_submission.zip`！

> 💡 **小提示**：和弦與 Soprano 請用空格或逗號隔開成 **16 個 token**；每拍的 Soprano **正拍音** 必須是該拍和弦內音，第 1 拍不能寫 `~`。"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 5-1：編輯你的 16 拍和弦與主旋律
#@markdown 若選 `"use_custom_below"`，就會使用你在下面手填的和弦與 Soprano；也可先選內建範例快速試玩：
MELODY_TEMPLATE = "use_custom_below"  #@param ["use_custom_below", "canon_climax", "pop_1564", "minor_baroque"]
CUSTOM_KEY = "C"  #@param ["C", "G", "D", "F", "Am", "Dm", "Em"]
CUSTOM_BPM = 96  #@param {type:"integer"}
CUSTOM_CHORDS = "C C G/B G/B Am Am Em Em F F C C Dm G7 C C"  #@param {type:"string"}
CUSTOM_SOPRANO = "E5 E5-F5 G5 D5-E5 C5 C5-D5 B4 B4-G4 A4 A4-B4 C5 G4-A4 F4-A4 D5-B4 C5 ~"  #@param {type:"string"}

if MELODY_TEMPLATE != "use_custom_below":
    p = lu.PRESET_MELODIES[MELODY_TEMPLATE]
    MY_KEY = p["key"]
    MY_BPM = p["bpm"]
    MY_CHORDS = list(p["chords"])
    MY_SOPRANO = list(p["soprano"])
else:
    MY_KEY = CUSTOM_KEY
    MY_BPM = int(CUSTOM_BPM)
    MY_CHORDS = lu.parse_token_list(CUSTOM_CHORDS)
    MY_SOPRANO = lu.parse_token_list(CUSTOM_SOPRANO)

print(f"目前選用：Key={MY_KEY}, BPM={MY_BPM}")
print("Chords :", MY_CHORDS)
print("Soprano:", MY_SOPRANO)"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 5-2：1 秒檢查旋律與和弦格式是否合法
INPUT_OK, INPUT_ERRORS = lu.validate_custom_input(MY_KEY, MY_CHORDS, MY_SOPRANO, bpm=MY_BPM)
assert INPUT_OK, "請根據上方提示修改和弦或 Soprano 後再執行下一個 Cell！" """
        )
    )

    cells.append(
        code_cell(
            """#@title Part 5-3：生成你的四部和聲伴奏與 WAV 音檔（支援多版本對比）
#@markdown 填入想比較的版本（逗號分隔），可用選項：`gold_dp, v2.0, v2.1, v2.2, v2.3`
VERSIONS_TO_RUN = "gold_dp, v2.3"  #@param {type:"string"}

TRACK_A_RUN = None
TRACK_A_RESULTS = {}
allowed_versions = ("gold_dp", *lu.VERSION_LOCAL_DIRS)
versions_list = list(dict.fromkeys(x.strip() for x in VERSIONS_TO_RUN.split(",") if x.strip()))
if not versions_list:
    raise ValueError("請在 VERSIONS_TO_RUN 至少填一個版本，例如 gold_dp, v2.3。")
invalid_versions = [version for version in versions_list if version not in allowed_versions]
if invalid_versions:
    raise ValueError(
        f"不支援的版本：{', '.join(invalid_versions)}。可用版本：{', '.join(allowed_versions)}。"
    )

print(f"{'Version':<10} | {'Total':>6} | {'Harm':>6} | {'Struct':>6} | {'Var':>6} | {'Comp':>5} | {'PViol':>5} | {'Orn':>3} | {'Stag':>4}")
print("-" * 78)

for ver in versions_list:
    res = lu.generate_and_export(
        key=MY_KEY,
        chords=MY_CHORDS,
        soprano=MY_SOPRANO,
        version=ver,
        source=WEIGHTS_SOURCE,
        hf_repo_id=HF_REPO_ID,
        bpm=MY_BPM,
        best_of=INFERENCE_BEST_OF,
        show_progress=True,
        show_llm_io=SHOW_LLM_IO,
        out_dir="lab_outputs/track_a",
        prefix=f"my_{ver.replace('.', '')}_{MY_KEY}",
    )
    TRACK_A_RESULTS[ver] = res
    ev = res["eval"]
    print(
        f"{ver:<10} | {ev['total_score']:>6.3f} | {ev['harmony_score']:>6.3f} | "
        f"{ev['structure_counterpoint_score']:>6.3f} | {ev['variation_musicality_score']:>6.3f} | "
        f"{ev['completeness_rate']:>5.2f} | {ev['parallel_violations']:>5d} | "
        f"{ev['valid_ornaments']:>3d} | {ev['staggered_beats']:>4d}"
    )

for ver, res in TRACK_A_RESULTS.items():
    if not SHOW_LLM_IO or ver == "gold_dp":
        print(f"\\n=== {ver} 生成的 <satb> ===")
        print(res["raw"])
    audio_ready = lu.display_audio_player(
        wav_path=res["wav_path"],
        mid_path=res["mid_path"],
        title=f"你的旋律 + {ver} 伴奏（Total={res['eval']['total_score']:.3f}）",
    )
    if audio_ready and res["wav_path"] is None and res["mid_path"]:
        res["wav_path"] = str(Path(res["mid_path"]).with_suffix(".wav"))

TRACK_A_RUN = {
    "inputs": (MY_KEY, MY_BPM, tuple(MY_CHORDS), tuple(MY_SOPRANO)),
    "versions": tuple(versions_list),
}"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 5-4：打包 Track A 繳交檔案 (`trackA_submission.zip`)
import json

if globals().get("TRACK_A_RUN") is None:
    raise RuntimeError("請先完成 Part 5-3 生成，再打包 Track A。")
current_inputs = (MY_KEY, MY_BPM, tuple(MY_CHORDS), tuple(MY_SOPRANO))
if current_inputs != TRACK_A_RUN["inputs"]:
    raise RuntimeError("旋律或和弦設定已變更。請重跑 Part 5-3，再打包 Track A。")

artifacts = []
missing = []
for version in TRACK_A_RUN["versions"]:
    result = TRACK_A_RESULTS.get(version, {})
    for field, label in (("wav_path", "WAV"), ("mid_path", "MIDI"), ("abc_path", "ABC")):
        path = Path(result[field]) if result.get(field) else None
        if path is None or not path.is_file() or path.stat().st_size == 0:
            missing.append(f"{version} 的 {label}")
        else:
            artifacts.append(path)
if missing:
    raise FileNotFoundError(
        "Track A 未打包。請確認 Part 5-3 產出以下檔案：\\n- " + "\\n- ".join(missing)
    )

track_a_summary_path = Path("lab_outputs/track_a/trackA_summary.json")
track_a_summary_path.write_text(
    json.dumps(
        {
            "key": MY_KEY,
            "bpm": MY_BPM,
            "chords": MY_CHORDS,
            "soprano": MY_SOPRANO,
            "results": {
                version: {field: TRACK_A_RESULTS[version][field] for field in ("eval", "raw", "hacks")}
                for version in TRACK_A_RUN["versions"]
            },
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

lu.package_submission(
    [track_a_summary_path, *artifacts], "lab_outputs/trackA_submission.zip", require_all=True
)"""
        )
    )

    # ------------------------------------------------------------------
    # Part 6: Track B (90+) Custom Reward Sandbox & GRPO Fine-Tuning
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## Part 6：🧪 Track B 進階區（90+ 分）— 自訂你的 Reward 設計並重新 Fine-Tune！

想挑戰 **90+ 分**？這區讓你直接接管 RLHF 的核心——**修改 Reward Function**，然後在 **Colab T4 GPU** 上從 `v2.3` LoRA 接續做快速 GRPO 微調（預設 40 steps，約 10–15 分鐘就能聽出風格改變！）。

### 🛠️ 三步完成 Track B
1. **設計你的 Reward**（修改 `CUSTOM_REWARD_CONFIG` 與 `custom_musicality_bonus`）：
   - 配方靈感 A（**極簡抒情流**）：調高 `free_offbeat_bonus` 或調低 `w_orn`，並在 `custom_musicality_bonus` 獎勵更多長延音 `~`！
   - 配方靈感 B（**巴洛克密集對位流**）：把 `w_orn` / `w_stag` 調高、並獎勵經過音（`passing_count`）與錯開拍（`staggered_beats`）！
   - 配方靈感 C（**潔癖無瑕對位流**）：把 `parallel_decay` 調得更嚴格（例如 `0.60`），或額外獎勵 `parallel_violations == 0`！
2. **跑 1 秒 Sanity Check**：先確認你寫的新 Reward 不會被「踩到底單音」或「`~-同音高`」鑽漏洞。
3. **執行 Fast GRPO Fine-Tuning & 對比音檔**：同一首 Part 5 旋律，輸出 `Before (v2.3)` vs `After (Custom GRPO)` 的 `.wav` 與指標變化！"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 6-1：設計你自己的 Reward（可調整權重 + 撰寫自訂加分函式）
CUSTOM_REWARD_CONFIG = rv.get_reward_preset("v2.3")

# 1) 可自由調整預設 Reward 參數（例如調嚴平行五八度衰減、調整裝飾與錯開比例等）
CUSTOM_REWARD_CONFIG.update({
    "parallel_decay": 0.68,               # 預設 0.76；越小對平行五八度越嚴格
    "var_weights": (0.04, 0.04, 0.12, 0.14),  # (內聲部流動, 不重複呆板音, 錯開拍, 裝飾音)
    "illegal_offbeat_penalty": 0.025,     # 非法反拍每次扣分
    "free_offbeat_bonus": 0.0,            # 警告：設太大容易引發 v2.2 避險躺平！
})

# 2) 自訂風格加分函式（會自動限制在 [-0.25, +0.25] 以確保訓練穩定）
def custom_musicality_bonus(ev: dict, b_toks: list[str], t_toks: list[str], a_toks: list[str]) -> float:
    \"\"\"
    可用指標 ev 包含：
      - ev['parallel_violations'] : 平行五八度次數
      - ev['valid_ornaments']     : 合法裝飾音總數 (passing + neighbor + suspension + arpeggio)
      - ev['passing_count']       : 經過音數量
      - ev['suspension_count']    : 留音數量
      - ev['staggered_beats']     : 錯開拍數 (0~16)
      - ev['tie_count']           : 連結線 ~ 次數
      - ev['on_beat_legality_rate']: 正拍和弦音合法率 (0~1)
      - b_toks / t_toks / a_toks  : 三聲部的 16 拍 token list
    \"\"\"
    if ev["on_beat_legality_rate"] < 0.90 or ev["illegal_offbeats"] > 1:
        return -0.05  # 和聲前提：不合法就先不給風格加分

    bonus = 0.0
    # 【預設範例：鼓勵 Bass 八分音符流動 + 零平行五八度額外加分】
    bass_eighths = sum(1 for tok in b_toks if "-" in tok and not tok.startswith("~-"))
    bonus += min(0.06, 0.015 * bass_eighths)
    if ev["parallel_violations"] == 0:
        bonus += 0.04
    return bonus

print("Custom reward config loaded!")"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 6-2：1 秒 Reward 健檢（開訓前先檢查會不會被鑽漏洞！）
SANITY_REPORT = rv.run_reward_sanity_check(
    config=CUSTOM_REWARD_CONFIG,
    custom_bonus_fn=custom_musicality_bonus,
    verbose=True,
)"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 6-3：使用你的 Reward 進行 GRPO Fine-Tuning（需 Colab T4 GPU）
#@markdown 安全開關：確認 Sanity Check 無誤且已切換到 **T4 GPU** 後，改為 `True` 即可開始微調！
RUN_CUSTOM_FINETUNE = False  #@param {type:"boolean"}
CUSTOM_GRPO_STEPS = 40  #@param {type:"integer"}
CUSTOM_FROM_SCRATCH = False  #@param {type:"boolean"}
CUSTOM_FULL_TRAIN = False  #@param {type:"boolean"}

CUSTOM_TRAIN_OUT = None
if RUN_CUSTOM_FINETUNE:
    CUSTOM_TRAIN_OUT = lu.run_stage_training(
        version="custom_track_b",
        full_train=CUSTOM_FULL_TRAIN,
        custom_config=CUSTOM_REWARD_CONFIG,
        custom_bonus_fn=custom_musicality_bonus,
        init_lora_version=None if CUSTOM_FROM_SCRATCH else "v2.3",
        from_scratch=CUSTOM_FROM_SCRATCH,
        hf_repo_id=HF_REPO_ID,
        output_dir="student_runs",
        grpo_steps_override=CUSTOM_GRPO_STEPS,
    )
    lu.plot_reward_curve(CUSTOM_TRAIN_OUT["log_history"], title="Track B Custom GRPO Reward Curve")
else:
    print("目前 RUN_CUSTOM_FINETUNE = False（未執行訓練）。若要挑戰 90+ 分，請先在 Part 0 開啟 ENABLE_TRAINING_DEPS 並選取 T4 GPU，再將此處改為 True。")"""
        )
    )

    cells.append(
        code_cell(
            """#@title Part 6-4：微調前後 A/B 實戰對比（Before v2.3 vs After Custom GRPO）+ 打包 Track B
if globals().get("CUSTOM_TRAIN_OUT") is None:
    print("尚未執行 Part 6-3 微調，請先將 RUN_CUSTOM_FINETUNE 設為 True 並跑完訓練。")
else:
    before_res = lu.generate_and_export(
        key=MY_KEY,
        chords=MY_CHORDS,
        soprano=MY_SOPRANO,
        version="v2.3",
        source=WEIGHTS_SOURCE,
        hf_repo_id=HF_REPO_ID,
        bpm=MY_BPM,
        best_of=INFERENCE_BEST_OF,
        show_progress=True,
        show_llm_io=SHOW_LLM_IO,
        out_dir="lab_outputs/track_b",
        prefix=f"before_v23_{MY_KEY}",
        config=CUSTOM_REWARD_CONFIG,
        custom_bonus_fn=custom_musicality_bonus,
    )
    after_res = lu.generate_and_export(
        key=MY_KEY,
        chords=MY_CHORDS,
        soprano=MY_SOPRANO,
        version=CUSTOM_TRAIN_OUT["lora_dir"],
        source="local",
        bpm=MY_BPM,
        best_of=INFERENCE_BEST_OF,
        show_progress=True,
        show_llm_io=SHOW_LLM_IO,
        out_dir="lab_outputs/track_b",
        prefix=f"after_custom_{MY_KEY}",
        config=CUSTOM_REWARD_CONFIG,
        custom_bonus_fn=custom_musicality_bonus,
    )

    eb, ea = before_res["eval"], after_res["eval"]
    print(f"\\n{'Metric (用你的新 Reward 評分)':<30} | {'Before (v2.3)':>14} | {'After (Custom)':>14}")
    print("-" * 66)
    for lbl, k in [
        ("Total Score", "total_score"),
        ("Custom Bonus", "custom_bonus"),
        ("Parallel Violations", "parallel_violations"),
        ("Valid Ornaments", "valid_ornaments"),
        ("Staggered Beats", "staggered_beats"),
        ("Ties (~)", "tie_count"),
        ("Illegal Off-beats", "illegal_offbeats"),
    ]:
        print(f"{lbl:<30} | {float(eb.get(k, 0)):>14.3f} | {float(ea.get(k, 0)):>14.3f}")

    lu.display_audio_player(wav_path=before_res["wav_path"], mid_path=before_res["mid_path"], title="微調前：v2.3 基準模型")
    lu.display_audio_player(wav_path=after_res["wav_path"], mid_path=after_res["mid_path"], title="微調後：你的 Custom GRPO 模型")

    import json
    track_b_report = Path("lab_outputs/track_b/trackB_report.json")
    track_b_report.write_text(
        json.dumps(
            {
                "custom_config": CUSTOM_REWARD_CONFIG,
                "train_summary": CUSTOM_TRAIN_OUT["summary"],
                "before_eval": eb,
                "after_eval": ea,
                "before_raw": before_res["raw"],
                "after_raw": after_res["raw"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    lu.package_submission(
        [
            track_b_report,
            before_res["wav_path"], before_res["mid_path"], before_res["abc_path"],
            after_res["wav_path"], after_res["mid_path"], after_res["abc_path"],
        ],
        "lab_outputs/trackB_submission.zip",
    )"""
        )
    )

    # ------------------------------------------------------------------
    # Part 7: Submission Checklist & Reflection
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """---
## Part 7：繳交檢查清單與思考題（Reflection）

### ✅ 繳交確認
- **挑戰 85+ 分（Track A）**：
  - [ ] 執行完 Part 1 ~ Part 4 並聽過 `v2.0 → v2.3` 的差異
  - [ ] 完成 Part 5 手填旋律並生成 `.wav` 音檔，繳交 `lab_outputs/trackA_submission.zip` 與此執行過之 `.ipynb`
- **挑戰 90+ 分（Track B）**：
  - [ ] 除了上述 Track A 項目外，完成 Part 6 修改 Reward + 通過 Sanity Check + 完成 Fast GRPO Fine-Tuning
  - [ ] 繳交 `lab_outputs/trackB_submission.zip`（含微調前後對比 `.wav` 與報告），並在下方填寫思考題

---

### 📝 思考題（挑戰 90+ 分必填，請直接編輯此文字格回答）

1. **比較 Part 1 ~ Part 4 的音檔後，哪一個版本的問題最出乎你的意料？（例如：斷崖卡死、鑽漏洞、或是避險躺平）為什麼？**
   > *你的回答：*

2. **你在 Part 6 如何修改 Reward 設計？微調後的 `.wav` 音檔與各項指標（裝飾數、平行五八度、Bass 流動等）是否如預期朝你想要的方向改變？**
   > *你的回答：*

3. **執行自訂訓練或 Sanity Check 的過程中，你覺得這個新 Reward 有沒有可能被模型用某種取巧方式鑽漏洞（Reward Hacking）？你會怎麼防範？**
   > *你的回答：*"""
        )
    )

    return cells


def main() -> None:
    cells = build_cells()
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated {OUT_NB} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
