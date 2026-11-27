# Notebook Workflow Structure — `Gemma3_(4B).ipynb`

This document maps the complete end-to-end architecture, cell structure, data cleaning pipeline, QLoRA precision strategy, loss analysis loop, and experiment comparison inside [Gemma3_(4B).ipynb](file:///d:/ITC/Year%205/ADV-Advance%20Programming/TP/Fine-Tuning_Experiement/Gemma3_(4B).ipynb).

- **Total Cells:** **70** (**31 code cells** + **39 markdown cells**)
- **Execution Status:** **All 31 / 31 code cells executed cleanly in Google Colab (`Tesla T4`, 14.56 GB VRAM) with zero errors.**

---

## 1. End-to-End Notebook Flowchart

```mermaid
flowchart TD
    Start(["Start in Google Colab (Tesla T4 GPU)"]) --> Sec0["Section 0 (Cell 0): Course Summary & Objectives 1-4 Roadmap"]
    Sec0 --> Sec1["Section 1 (Cell 2): Single Top pip install Cell (Preserve Colab Pillow/NumPy/Torch)"]
    Sec1 --> RunChoice{"Run Exp 1 or Jump to Exp 2?"}

    %% Experiment 1 Branch
    RunChoice -- "Review / Re-run Baseline" --> Sec2A["Section 2 (Cells 5-17): Load gemma-3-4b-it (4-bit, LoRA r=8) + ACLEDA CSV (521 rows)"]
    Sec2A --> Sec2B["Cells 19-23: SFTTrainer (lr=2e-4, linear, 60 steps, No Val) + Response Masking"]
    Sec2B --> Sec2C["Cells 25-31: Train Baseline (4.67m, 5.08 GB VRAM, Loss 3.2791 -> 1.3945) & Save Exp 1 Adapter"]
    Sec2C --> Sec3Start

    %% Shortcut directly to Experiment 2
    RunChoice -- "Colab Shortcut: Skip Section 2" --> Sec3Start["Section 3 (Cell 34): Load EXP1_SUMMARY + Clear GPU VRAM (~13.26 GB free)"]

    %% Experiment 2 Data Pipeline
    Sec3Start --> LocateData{"Cell 36: Locate Khmer FAQ Datasets in Drive / Colab"}
    LocateData -- "Raw CSVs Found" --> CleanRaw["Merge & Clean: Drop 46 Tax TOC rows, Strip Numbers & Echoes, Deduplicate -> 418 Clean Rows"]
    LocateData -- "Pre-Cleaned CSV Found" --> LoadClean["Load merged_khmer_faq_cleaned.csv (418 Clean Rows)"]
    CleanRaw --> EDA["Cell 38: Plot EDA Charts (Raw vs Clean & Answer Length Distributions)"]
    LoadClean --> EDA
    EDA --> Split["Cell 40: Stratified 85/15 Split -> 355 Train / 63 Validation"]

    %% Experiment 2 QLoRA Training
    Split --> LoadExp2["Section 4 (Cell 43): Load Dynamic 4-bit NF4 Gemma 3"]
    LoadExp2 --> GPUCheck{"Native BF16 Supported (L4/A100/H100)?"}
    GPUCheck -- "Yes" --> DtypeBF16["Compute Dtype: torch.bfloat16 (fp16=False)"]
    GPUCheck -- "No (Tesla T4)" --> DtypeFP32["Compute Dtype: Safe float32 Auto-Compute (fp16=False)"]
    DtypeBF16 --> LoRA16
    DtypeFP32 --> LoRA16
    LoRA16["Cell 45: Attach LoRA Adapters (r=16, alpha=16, 29.8M trainable params)"] --> ChatFmt["Cell 47: Apply gemma-3 Chat Template & Audit Token Lengths (Max 1331 <= 2048)"]
    ChatFmt --> TrainerSetup["Cell 49: SFTConfig (3 Epochs, lr=1e-4, cosine, eval every 10 steps) + Mask Train & Val"]
    TrainerSetup --> TrainExp2["Cell 51: Run trainer_exp2.train() (135 steps, 19.81m, 6.55 GB VRAM) -> Best Step 135"]

    %% Loss Analysis & Comparison
    TrainExp2 --> LossExtract["Section 5 (Cell 54): Extract Train/Val Logs, Generalization Gap (+0.0978) & Perplexity (2.88)"]
    LossExtract --> FitCheck{"Automated Fit Diagnosis"}
    FitCheck -- "Val Loss Rebounds" --> Overfit["Overfitting Detected -> Restored Best Checkpoint"]
    FitCheck -- "Both Losses High" --> Underfit["Underfitting Detected -> Recommend Higher Epochs / Rank"]
    FitCheck -- "Low & Close Plateau (Actual Result)" --> GoodFit["GOOD FIT / WELL-GENERALIZED (Val Loss 1.0566 @ Step 135)"]
    Overfit --> LossPlot
    Underfit --> LossPlot
    GoodFit --> LossPlot

    LossPlot["Cell 56: Plot 3-Panel Loss Analysis Dashboard (exp2_loss_analysis.png)"] --> CompTable["Section 6 (Cell 59): Build Exp 1 vs. Exp 2 Comparison Table"]
    CompTable --> CompPlot["Cell 61: Plot 3-Panel Exp 1 vs. Exp 2 Comparison Graphs (exp1_vs_exp2_comparison.png)"]
    CompPlot --> InferTest["Cell 63: Qualitative Inference on 3 Unseen Validation Prompts (Tax GDT + Cellcard)"]
    InferTest --> SaveOut["Section 7 (Cell 66): Save Best LoRA Adapter + experiment_comparison_report.json to Drive"]
    SaveOut --> ExportTxt["Cell 68: Export Readable Notebook Transcript (.txt) to Drive"]
    ExportTxt --> Done(["Done"])
```

---

## 2. Dataset Cleaning & Merge Pipeline (Section 3, Cell 36)

Before Experiment 2 fine-tuning begins, raw scraped datasets inside [smart-khmer-dataset/data](file:///d:/ITC/Year%205/ADV-Advance%20Programming/TP/Fine-Tuning_Experiement/smart-khmer-dataset/data) pass through the cleaning pipeline (mirrored in both [merge_and_clean_datasets.py](file:///d:/ITC/Year%205/ADV-Advance%20Programming/TP/Fine-Tuning_Experiement/smart-khmer-dataset/merge_and_clean_datasets.py) and Cell 36 of the notebook):

```mermaid
flowchart LR
    T["tax_gov_faq.csv (447 raw rows)"] --> T1["Drop 46 Table-of-Contents rows (សំណួរ និងចម្លើយ ...)"]
    T1 --> T2["Strip Khmer/ASCII leading numbers (១. ៣. ១០.)"]
    T2 --> T3["Fix 229 soft-hyphens & 11 PUA Wingdings bullets -> clean ' - '"]
    T3 --> T4["Deduplicate 4 repeated questions -> 397 clean rows"]

    C["cellcard_faq.csv (21 raw rows)"] --> C1["Strip 'ចម្លើយ [repeated question]' echo prefix -> 21 clean rows"]

    S["smart_faq.csv (0 rows currently)"] --> S1["Gracefully skipped when empty (auto-cleans ZWSP if populated later)"]

    T4 --> M["Merged & Verified Dataset: 418 Clean Q&A Pairs"]
    C1 --> M
    S1 --> M

    M --> Out1["merged_khmer_faq_cleaned.csv / .jsonl"]
    M --> Split["Stratified 85/15 Split -> 355 Train / 63 Validation"]
```

---

## 3. Section-by-Section Cell Directory

| Section | Cell Range | Code Cells | Core Purpose & Key Operations |
| :--- | :---: | :---: | :--- |
| **Section 0 — Course Summary** | Cell `0` | — | Learning Objectives 1–4 roadmap, LLM fine-tuning lifecycle, LoRA math, `-pt` vs `-it`, QLoRA precision guide |
| **Section 1 — Environment Setup** | Cells `1–3` | Cell `2` | Consolidated single-cell `pip install` at the top of the notebook (preserves Colab's `Pillow`, `torch`, `numpy`, and plotting stack) |
| **Section 2 — Experiment 1 (Baseline)** | Cells `4–32` | Cells `5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31` | Baseline run on `dataasilida_cleaned.csv` (521 ACLEDA Banking rows), `r=8`, `lr=2e-4`, `linear`, `max_steps=60`, no validation split, preserved Colab outputs |
| **Section 3 — Experiment 2 Data Prep** | Cells `33–41` | Cells `34, 36, 38, 40` | Snapshot `EXP1_SUMMARY` & clear GPU VRAM, merge & clean Tax GDT + Cellcard FAQ (418 rows), plot EDA charts, 85/15 stratified train/val split (`355 / 63`) |
| **Section 4 — Experiment 2 Training** | Cells `42–52` | Cells `43, 45, 47, 49, 51` | Dynamic 4-bit NF4 QLoRA + BF16/safe-FP32 dtype (`fp16=False`), `r=16`/`alpha=16`, `lr=1e-4`, `cosine`, `num_train_epochs=3`, `eval_strategy="steps"` (`eval_steps=10`), dual response masking (`-100`), train & restore best checkpoint |
| **Section 5 — Loss Analysis** | Cells `53–57` | Cells `54, 56` | Extract train & validation loss history, compute 5-step moving average, Generalization Gap (`eval_loss - train_loss`), Validation Perplexity, automated Overfit/Underfit/Good-Fit diagnosis, 3-panel dashboard |
| **Section 6 — Comparison & Evaluation** | Cells `58–64` | Cells `59, 61, 63` | Build `comparison_df` table, plot 3-panel Exp 1 vs. Exp 2 charts (learning curves, loss bars, VRAM & runtime), run unseen validation inference across Tax GDT & Cellcard |
| **Section 7 — Save & Export** | Cells `65–69` | Cells `66, 68` | Save Exp 2 LoRA adapter + `experiment_comparison_report.json`, optional 16-bit merge / GGUF / HF Hub toggles, export readable `.txt` transcript |

---

## 4. Experiment 1 vs. Experiment 2 Configuration Flow

| Dimension | Experiment 1 (Section 2) | Experiment 2 (Sections 3–6) |
| :--- | :--- | :--- |
| **Dataset** | `dataasilida_cleaned.csv` (**521** ACLEDA rows) | `merged_khmer_faq_cleaned.csv` (**418** clean rows: 397 Tax GDT + 21 Cellcard) |
| **Train / Val Split** | `521` train / `0` validation | Stratified **355** train (85%) / **63** validation (15%) |
| **Quantization & Dtype** | `unsloth/gemma-3-4b-it` (`load_in_4bit=True`, T4 fallback) | `unsloth/gemma-3-4b-it-unsloth-bnb-4bit` (Dynamic 4-bit NF4 + `bfloat16` or safe T4 `float32`, `fp16=False`) |
| **LoRA Adapter** | `r=8`, `lora_alpha=8` (`0.35%` = 14.9M params) | `r=16`, `lora_alpha=16`, `use_gradient_checkpointing="unsloth"` (~0.69% = ~29.8M params) |
| **Optimizer Schedule** | `lr=2e-4`, `linear`, `warmup_steps=5`, `max_steps=60` | `lr=1e-4`, `cosine`, `warmup_steps=12`, `num_train_epochs=3` (~135 steps) |
| **Loss Masking** | Train set masked (`-100`) | **Both** Train and Validation sets verified masked (`-100`) |
| **Diagnostics & Outputs** | Step-by-step training loss table | Automated fit classifier, 3-panel Loss Dashboard, 3-panel Exp 1 vs. Exp 2 comparison charts, held-out inference, JSON report |

---

## 5. Executed Google Colab Results & Analysis

All **31 code cells** completed on Google Colab (**Tesla T4**, `14.563 GB` VRAM, Unsloth `2026.11.12`, Transformers `5.22.1`) without errors or `NaN` instability.

### 5.1 Experiment 1 vs. Experiment 2 Observed Metrics

| Metric | Experiment 1 (Baseline) | Experiment 2 (New Merged) | Interpretation |
| :--- | :---: | :---: | :--- |
| **Dataset Domain** | ACLEDA Banking FAQ | GDT Tax + Cellcard Telecom FAQ | Experiment 2 covers two distinct real-world Khmer domains |
| **Clean Rows (Train / Val)** | `521` (`521` / `0`) | `418` (`355` / `63`) | Experiment 2 adds a stratified 15% validation set (`337/60` Tax + `18/3` Cellcard) |
| **Median Answer Length** | `231` chars | `502` chars *(max `2,629`)* | Answers in Experiment 2 are **2.17x longer** and more technical |
| **Token Length Range** | Not audited | Train `47–1,331` / Val `97–790` | **0 examples** truncated by `MAX_SEQ_LENGTH = 2048` |
| **QLoRA Precision** | 4-bit + Auto FP32 | Dynamic 4-bit NF4 + Safe FP32 (`fp16=False`) | Zero `float16` overflow errors on Tesla T4 |
| **Trainable LoRA Params** | `14,901,248` (`0.35%`, `r=8`) | `29,802,496` (`0.69%`, `r=16`) | Doubled capacity for longer multi-domain answers |
| **Schedule** | `lr=2e-4`, `linear`, `60` steps | `lr=1e-4`, `cosine`, `135` steps (`3` epochs) | Smooth cosine convergence across 3 full passes |
| **Initial Train Loss (Step 1)** | `3.2791` | `3.1786` | Similar starting point on Khmer FAQ text |
| **Final Train Loss** | `1.3945` (`-57.5%`) | `0.8843` raw / `0.9589` 5-step MA (`-72.2%` raw / `-69.8%` MA) | Experiment 2 reached substantially lower training loss |
| **Best Validation Loss** | `N/A` *(no val split)* | **`1.0566`** at **Step 135** (`Perplexity = 2.88`) | Monotonic improvement across all 14 validation checkpoints |
| **Training Runtime** | `4.67 min` (`280.1 s`) | `19.81 min` (`1,188.6 s`) | Proportional to 2.25x more steps, `r=16`, longer sequences, and 14 eval passes |
| **Peak GPU VRAM** | `5.08 GB` (`34.9%`) | **`6.55 GB`** (`45.0%`, `+0.86 GB` for QLoRA+Eval) | Fits comfortably within T4's `14.56 GB` limit with ~8 GB headroom |

### 5.2 Experiment 2 Loss Analysis (Objective 3: Overfitting vs. Underfitting)

| Step | Epoch | Smooth Train Loss | Validation Loss | Generalization Gap (`Val - Train`) | Validation Perplexity |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | `0.22` | `2.6195` | `2.2430` | `-0.3765` | `9.42` |
| `20` | `0.45` | `1.5770` | `1.6045` | `+0.0275` | `4.98` |
| `30` | `0.67` | `1.2858` | `1.3740` | `+0.0881` | `3.95` |
| `40` | `0.90` | `1.1805` | `1.2614` | `+0.0809` | `3.53` |
| `50` | `1.11` | `1.0568` | `1.2001` | `+0.1433` | `3.32` |
| `60` | `1.34` | `0.9786` | `1.1552` | `+0.1765` | `3.17` |
| `70` | `1.56` | `1.0278` | `1.1215` | `+0.0937` | `3.07` |
| `80` | `1.79` | `1.0264` | `1.0943` | `+0.0679` | `2.99` |
| `90` | `2.00` | `1.0623` | `1.0761` | `+0.0138` | `2.93` |
| `100` | `2.22` | `0.9161` | `1.0654` | `+0.1493` | `2.90` |
| `110` | `2.45` | `0.9642` | `1.0606` | `+0.0964` | `2.89` |
| `120` | `2.67` | `0.9379` | `1.0577` | `+0.1198` | `2.88` |
| `130` | `2.90` | `0.8332` | `1.0567` | `+0.2235` | `2.88` |
| **`135`** | **`3.00`** | **`0.9589`** | **`1.0566`** *(Best)* | **`+0.0978`** | **`2.88`** |

- **Automated Diagnosis:** **`GOOD FIT / WELL-GENERALIZED`**
- **Key Takeaways:**
  1. **Zero Validation Rebound (`+0.0000`):** Validation loss decreased continuously from `2.2430` (Step 10) to `1.0566` (Step 135) without ever turning upward, proving that 3 epochs with `lr=1e-4` + `cosine` decay did **not** overfit.
  2. **Small Generalization Gap (`+0.0978`):** Training and validation curves tracked closely together throughout training and stayed well below the `+0.30` overfitting alert threshold.
  3. **Natural Convergence Plateau:** Between Steps `110` and `135`, validation loss slowed from `1.0606 -> 1.0566` (`Perplexity 2.89 -> 2.88`), showing the cosine scheduler brought the adapters smoothly to convergence right at Epoch 3.

### 5.3 Qualitative Inference Findings on Unseen Validation Prompts (Cell 63)

Testing the best checkpoint (`checkpoint-135`) on 3 completely unseen validation questions revealed **both the strengths and the real-world limits of small-dataset SFT**:

| Test | Domain | Question Summary | Observed Model Behavior | Why This Happened & Practical Lesson |
| :---: | :--- | :--- | :--- | :--- |
| **Test 1** | `tax_gov_faq` | Duties of the Tax Crime Investigation Department | Replied with a polite Khmer refusal (`"តំណួរនេះមិនអាចឆ្លើយបាន..."`) instead of listing the department's statutory duties | **Closed-book unseen fact:** With only `337` tax training examples, the model has not memorized specific unseen GDT departmental duties, so Gemma 3's instruction-tuning safety prior triggered a refusal rather than inventing duties |
| **Test 2** | `tax_gov_faq` | Re-activating `e-Filing` Windows Desktop App on a new PC | Generated fluent, clean 4-step Khmer instructions referencing MEF & Tax Registration Certificate, **but missed the exact ground-truth rule** (using the emailed **License Key** per Circular 003 MEF) | **Style learned, facts hallucinated:** SFT taught the model formal Khmer step-by-step style and GDT terminology without numbering prefixes, but specific procedural facts not seen during training can still be hallucinated |
| **Test 3** | `cellcard_faq` | Checking if phone supports Cellcard `VoLTE` | Produced clean `-` bullet Khmer steps (`ការកំណត់ > ព័ត៌មាន VoLTE`) with **zero `"ចម្លើយ <question>"` echo**, though ground truth specifies `Settings > Cellular > Cellular Data Options > Voice & Data > VoLTE ON` or checking Cellcard's website | **Cleaning confirmed + few-shot limit:** Proves Cell 36's echo stripping worked cleanly; however, only `18` Cellcard training rows is too small for exact menu-path memorization |

> **Important ML Takeaway for Your Report:** Low loss (`1.0566`, `PPL = 2.88`) means the model became much better at **Khmer FAQ formatting, domain vocabulary, and phrasing** (zero scraper echoes, zero numbering artifacts). However, **supervised fine-tuning on ~355 Q&A rows cannot reliably inject exact unseen legal rules or phone settings** — in production, combining this fine-tuned Khmer adapter with **RAG (Retrieval-Augmented Generation)** over the cleaned FAQ corpus solves factual hallucination!

---

## 6. Saved Google Drive Outputs (Cells 36, 66 & 68)

| Artifact Saved on Google Drive | Purpose |
| :--- | :--- |
| `/content/drive/MyDrive/llms/smart-khmer-dataset/data/merged_khmer_faq_cleaned.csv` | Reusable 418-row cleaned & merged Khmer FAQ dataset |
| `/content/drive/MyDrive/llms/gemma3_exp2_khmer_faq/lora_adapter/` | Final best-checkpoint (`Step 135`) QLoRA adapter & Gemma 3 tokenizer |
| `/content/drive/MyDrive/llms/gemma3_exp2_khmer_faq/experiment_comparison_report.json` | Full JSON metrics, step-by-step logs, and Exp 1 vs. Exp 2 comparison payload |
| `/content/drive/MyDrive/Colab Notebooks/Gemma3_(4B)_readable.txt` | Plain-text archive of all notebook Markdown, code, and Colab outputs |
