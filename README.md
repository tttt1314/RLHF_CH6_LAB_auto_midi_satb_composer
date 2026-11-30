# RLHF Chapter 6 Lab — Auto MIDI SATB Composer (`satb_v2.3`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tttt1314/RLHF_CH6_LAB_auto_midi_satb_composer/blob/main/notebooks/RLHF_CH6_LAB_SATB_Composer.ipynb)
[![Hugging Face Weights](https://img.shields.io/badge/HuggingFace-tony1123%2Fsatb--grpo--v2--lab-yellow)](https://huggingface.co/tony1123/satb-grpo-v2-lab)

一個基於 **SFT + GRPO (Group Relative Policy Optimization)** 的四部和聲（SATB: Soprano, Alto, Tenor, Bass）自動編曲與可驗證獎勵強化學習（RLVR）實驗室。給定調性（Key）、16 拍和弦進行（Chord Progression）與高音主旋律（Soprano，含 8 分音符節奏變化），模型以 `Qwen/Qwen2.5-1.5B-Instruct`（4-bit LoRA，單張 Colab / GCP T4 GPU）自動生成兼具和聲理論合法性、對位獨立性、連結線（Tie）與裝飾音（Passing / Neighbor Tones）的三聲部伴奏（Bass / Tenor / Alto），並直接輸出標準 `.mid`、`.abc` 樂譜與可視化評測結果。

---

## 1. 問題定義與 Mode B 節奏語法

- **輸入（Prompt）**：
  - 調性 `Key`（如 `C`、`G`、`Am`、`Dm` 等大小調）
  - 16 拍和弦進行（4 小節 × 4/4 拍，支援 1/2/4 拍和弦時值與卡農式進行）
  - 16 拍 Soprano 旋律（支援四分音符如 `G5` 與八分音符對 `E5-F5`）
- **輸出（Completion）**：`<satb> ... </satb>` 區塊，包含 `B:`、`T:`、`A:` 三行各 16 個空白分隔 Token：
  - 單拍四分音符：`C4`
  - 八分音符對：`E4-F4`（正拍 + 反拍裝飾音 / 換音）
  - 連結線（Tie / Syncopation）：`~`（延音前拍）或 `~-G4`（前半拍延音＋反拍新音）
  - **嚴格語法約束**：第 1 拍禁止使用 `~` 或 `~-note`，且禁止 `~-同音高` 假錯開（`chord_repeat` loophole）。

---

## 2. 五項可驗證獎勵設計（總分 = `1.00`）

所有規則均實作於 `satb_v2_core.py`，由 TRL `GRPOTrainer` 平行給分（總權重 `1.00`）：

| Reward Function | Weight | 評分重點與關鍵防呆機制 |
| :--- | :---: | :--- |
| **1. Format** | `0.10` | `<satb>` 標籤完整、B/T/A 各 16 拍可解析；含第 1 拍 `~` 嚴格拒收 |
| **2. Harmony** | `0.28` | 正拍和弦內音合法率、Bass 根音／轉位匹配、三和弦／七和弦音組完整度 |
| **3. Structure / Counterpoint** | `0.27` | 聲部不交叉（`B ≤ T ≤ A ≤ S`）、平滑平行五/八度指數衰減 `0.76**violations`（消除 v2.0 懸崖問題） |
| **4. Variation & Musicality** | `0.30` | 內聲部流動率 `0.04` + 不重複呆板起音 `0.04` + 異拍錯開 `0.10` + 合法反拍裝飾音 `0.12` − 非法反拍平滑懲罰 `0.025 * illegal_offbeats` |
| **5. Mastery Bonus** | `0.05` | 高品質完整表現加權 |

---

## 3. 實驗結果：SATB v2.3 Held-out Evaluation（30 首未見樂曲）

訓練配置：`Qwen/Qwen2.5-1.5B-Instruct` 4-bit LoRA，`600` 首 SFT（3 epochs，含 90% deterministic-priority 可學習裝飾＋連結線範例）→ `120` 步 GRPO（`lr=1.5e-5`, `temperature=0.90`），於單張 NVIDIA T4 執行。

| 評估指標 (30 Held-out Pieces) | Base | SFT | **SFT+GRPO (v2.3)** | Gold DP (無裝飾基準) |
| :--- | :---: | :---: | :---: | :---: |
| `Clean <satb> Format (%)` | `0.00` | `90.00` | **`96.67`** | `100.00` |
| `On-Beat Legality (%)` | `0.00` | `87.15` | **`96.39`** | `100.00` |
| `Bass Match (%)` | `0.00` | `89.38` | **`96.67`** | `100.00` |
| `Chord Completeness (%)` | `0.00` | `79.38` | **`86.04`** | `100.00` |
| `No Crossing (%)` | `0.00` | `85.83` | `85.94` | `100.00` |
| `Zero Parallel 5/8 Pieces (%)` | `0.00` | `10.00` | `10.00` | `100.00` |
| `Mean Parallel Violations` | `0.00` | `2.40` | `2.20` | `0.00` |
| `Mean Illegal Off-beats` | `0.00` | `0.97` | **`0.03`** | `0.00` |
| `Inner Mobility (%)` | `0.00` | `80.56` | **`89.31`** | `93.56` |
| `Mean Static Re-Attacks` | `0.00` | `0.00` | **`0.00`** | `5.00` |
| `Mean Ties` | `0.00` | `14.93` | **`12.83`** | `0.00` |
| `Mean Valid Ornaments` | `0.00` | `4.20` | **`7.20`** | `0.00` |
| `Mean Staggered Beats (/16)` | `0.00` | `3.47` | **`6.33`** | `0.00` |
| `Variation+Musicality (0.30)` | `0.00` | `0.18` | **`0.29`** | `0.05` |
| **`Mean Total Reward (1.00)`** | `0.00` | `0.67` | **`0.83`** | `0.70` |
| **`Beat Gold DP (%)`** | `0.00` | `66.67` | **`96.67`** | `0.00` |

### 版本演進與 Ablation（v2.0 → v2.3）

- **v2.0**：平行五/八度在 `violations >= 2` 時直接歸類極低常數，造成梯度懸崖與和弦缺音；`Beat Gold DP = 0.00%`、`Mean Total Reward = 0.62`、`Completeness = 24.17%`、`Mean Parallel Violations = 5.50`、`Mean Valid Ornaments = 0.10`。
- **v2.1**：改為平滑衰減 `0.76**violations` 與可學習 `ornament_gold_dp`；`Beat Gold DP = 60.00%`、`Mean Total Reward = 0.76`、`Completeness = 80.83%`、`Mean Parallel Violations = 2.10`、`Mean Valid Ornaments = 2.73`、`Mean Staggered Beats = 4.67`。
- **v2.2**：堵住第 1 拍 `~` 與 `~-同音高` 假錯開漏洞並加入 4 拍長和弦進程，達成 `Clean Format = 100.00%`、`Mean Illegal Off-beats = 0.00`、`Mean Static Re-Attacks = 0.00`、`Completeness = 90.00%`，但因風險懲罰比達 1:4.5，引發避險收斂（`Mean Valid Ornaments = 0.33`）。
- **v2.3**：重新校正風險對稱性（移除無裝飾的免費加分、單一成功裝飾 `+0.040 > -0.025` 非法懲罰）並提升 SFT 裝飾比例至 90%；取得 `Beat Gold DP = 96.67%`、`Mean Total Reward = 0.83`、`Completeness = 86.04%`、`Mean Illegal Off-beats = 0.03`、`Mean Valid Ornaments = 7.20`、`Mean Staggered Beats = 6.33`。

---

## 4. 未見樂曲泛化展示（Pachelbel's Canon 高潮段 & Showcase）

- **Unseen Canon Climax（`C` 大調，卡農 4 拍長和弦高潮段 `5345 3451234567...`）**：
  - `demos/canon/canon_v23_grpo.mid`（Best-of-4, `seed=4`）：**`score = 0.9299`**, `p_viol = 0`, `orn = 6`, `stag = 5`, `reattack = 0`
- **Held-out Showcase 對比（GRPO vs. Gold DP）**：
  - Showcase 1 (`C` 調)：`0.880` vs `0.701`（`demos/showcase/v2_showcase_1_C_grpo.mid`）
  - Showcase 2 (`G` 調)：`0.810` vs `0.703`（`demos/showcase/v2_showcase_2_G_grpo.mid`）
  - Showcase 3 (`Am` 調)：`0.850` vs `0.690`（`demos/showcase/v2_showcase_3_Am_grpo.mid`）

---

## 5. 學生實驗 Notebook 導覽與快速開始 (Quickstart)

### 🎓 學生友善教學版（推薦）：[`notebooks/RLHF_CH6_LAB_SATB_Composer.ipynb`](notebooks/RLHF_CH6_LAB_SATB_Composer.ipynb)

本實驗室提供兩條完成軌道，讓不同算力與興趣的同學都能體驗 RLHF Reward Engineering：

- **Track A（85+ 分，CPU / Colab 免費版即可）**：
  1. **Part 1 ~ Part 4**：逐步體驗 `v2.0`（Reward Cliff）→ `v2.1`（`~-同音高` Reward Hacking 抓包現場）→ `v2.2`（1:4.5 避險躺平）→ `v2.3`（風險對稱校正），每個 Part 皆附 `Gold DP` vs `GRPO` **即時音檔比較播放器**，也可切換 `"pretrained"` / `"train"`。
  2. **Part 5**：手填自訂 16 拍和弦與 Soprano 主旋律（含防呆檢查），生成並試聽 `.wav` 伴奏音檔，匯出 `trackA_submission.zip`。
- **Track B（90+ 分，需 Colab T4 GPU）**：
  - 在 **Part 6** 修改 `CUSTOM_REWARD_CONFIG` 與 `custom_musicality_bonus()` → 執行 1 秒防漏洞健檢 → 從 `v2.3` LoRA 接續進行快速 GRPO 微調（~10–15 分鐘）→ 比較微調前後 `.wav` 與指標差異並匯出 `trackB_submission.zip`。

### 預訓權重（Hugging Face Hub）與上傳腳本

- 公開權重頁面：<https://huggingface.co/tony1123/satb-grpo-v2-lab>（包含 `v2.0`、`v2.1`、`v2.2`、`v2.3` 四個資料夾，Notebook Part 0 已預設填入 `HF_REPO_ID = "tony1123/satb-grpo-v2-lab"`）

```bash
huggingface-cli login
python3 scripts/upload_weights_hf.py --repo_id tony1123/satb-grpo-v2-lab
```

### 執行單元測試（不需 GPU）

```bash
pip install -r requirements.txt  # 僅跑核心與 Lab 測試只需 mido, matplotlib, numpy
python3 test_satb_v2.py
python3 test_lab_modules.py
```

### 研究參考版 Notebook 與本機／雲端 CLI

- 研究版完整一體腳本：[`notebooks/qwen_satb_v2_colab_t4.ipynb`](notebooks/qwen_satb_v2_colab_t4.ipynb)

```bash
# 完整 3-stage Base -> SFT -> GRPO 訓練 + Unseen Canon 自動推論
python3 train_satb_v2_sft_grpo.py --output_dir out_v23

# 使用已訓練的 v2.3 LoRA 推論卡農高潮段並輸出 MIDI / ABC / WAV
python3 infer_canon.py
```

> **注意**：`checkpoints/final_lora_v20` ~ `final_lora_v23` 與 `*.wav` 音檔已保留於本機資料夾中方便直接推論與試聽，並透過 `.gitignore` 排除於 Git 版本控制之外；所有 `.py`、`.ipynb`、評測 `.json`/`.log` 以及各階段／Showcase / Canon `.mid` 與 `.abc` 皆納入 Git 管理。

---

## 6. 專案目錄結構

```text
RLHF_CH6_LAB_auto_midi_satb_composer/
├── README.md
├── requirements.txt
├── .gitignore
├── satb_v2_core.py              # 和聲/對位/節奏解析器、DP 解答器、資料集與 5 項 GRPO Reward
├── reward_versions.py           # v2.0->v2.3 預設 Reward 切換、作弊偵測、Sanity Check 與自訂 Reward 介面
├── lab_utils.py                 # 學生輸入檢查、跨平台(CUDA/MPS/CPU)載入、WAV 轉檔播放與快速訓練封裝
├── train_satb_v2_sft_grpo.py    # 3-stage (Base -> SFT -> GRPO) 訓練與 Canon 自動評測主程式
├── test_satb_v2.py              # 核心對位與不變量單元測試
├── test_lab_modules.py          # Lab 模組、預設旋律、Stage Examples 與學生 Notebook AST 測試
├── infer_canon.py               # v2.3 LoRA 卡農高潮段獨立推論與音檔匯出腳本
├── patch_train_v22.py           # 既有 LoRA 接續訓練腳本
├── scripts/
│   ├── build_stage_examples.py  # 從實驗紀錄匯出 Part 1~4 A/B 比較音檔與清單
│   ├── build_student_notebook.py# 產生學生版 Lab Notebook
│   ├── generate_lab_figures.py  # 產生五線譜對位簡介、Pipeline 與 GRPO 架構圖
│   └── upload_weights_hf.py     # 一鍵上傳 v2.0~v2.3 LoRA 權重至 Hugging Face Hub
├── assets/                      # Lab 圖解 PNG（五線譜、SFT+GRPO Pipeline、GRPO 架構圖）
├── notebooks/
│   ├── RLHF_CH6_LAB_SATB_Composer.ipynb  # 學生友善互動版 Lab (Track A 85+ / Track B 90+)
│   └── qwen_satb_v2_colab_t4.ipynb       # 原始研究版 T4 實驗 Notebook
├── demos/
│   ├── stage_examples/          # Part 1~4 各階段 Gold DP vs GRPO 對比 MIDI/ABC (.wav 本機保留)
│   ├── canon/                   # Unseen Canon Climax MIDI / ABC (.wav 本機保留)
│   └── showcase/                # 3 首 Held-out A/B Showcase MIDI / ABC (.wav 本機保留)
├── results/
│   ├── v2_3/                    # v2.3 完整評測 JSON、GRPO log、Canon 結果與 run_v23.log
│   └── ablation/                # v2.0 / v2.1 / v2.2 消融實驗評測紀錄
└── checkpoints/                 # 本機 v2.0~v2.3 LoRA 權重 (Git 忽略)
```
