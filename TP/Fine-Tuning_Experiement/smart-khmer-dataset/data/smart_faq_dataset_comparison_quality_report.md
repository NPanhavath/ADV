# Smart Cambodia FAQ Dataset – Format Comparison & Quality Report

## 1. Overview

All three exported files (`smart_faq.jsonl`, `smart_faq.json`, and `smart_faq.csv`) contain the **exact same 53 Khmer Q&A pairs**. None of them is cleaner than the others in terms of raw text quality—the only differences are the **file format** and whether **extra metadata columns** (`category`, `source`) are included.

### Recommendation
Use **`smart_faq.jsonl`** for LLM fine-tuning. It is the cleanest format for training pipelines (such as Hugging Face `datasets`, Axolotl, or Unsloth) because it strips out unnecessary metadata and stores one Q&A pair per line.

---

## 2. File Format Comparison

| File | Rows | Columns | Best Use |
| :--- | :---: | :--- | :--- |
| **`smart_faq.jsonl`** | 53 | `input`, `output` | **LLM fine-tuning** (ready to load line-by-line) |
| **`smart_faq.json`** | 53 | `input`, `output`, `category`, `source` | **RAG or filtering** (useful if you want to filter by category) |
| **`smart_faq.csv`** | 53 | `input`, `output`, `category`, `source` | **Manual review** (easy to open, inspect, and edit in Excel) |

---

## 3. Data Quality Check (All 3 Files)

The scraped data is structurally clean, with no broken HTML tags or navigation garbage included.

* **Total Records:** 53 Q&A pairs
  * `5G Mobile`: **21** pairs
  * `5G for B2B`: **17** pairs
  * `General`: **15** pairs
* **Completeness:**
  * **0** missing values
  * **0** duplicate questions *(Note: 2 different questions share the same answer regarding 5G rollout expansion, which is normal.)*
* **Text Length:**
  * **Questions (`input`):** Average **53 characters** (min: 11, max: 101)
  * **Answers (`output`):** Average **172 characters** (min: 40, max: 448)

---

## 4. Three Things to Clean Before Fine-Tuning

Before feeding `smart_faq.jsonl` into a model, consider cleaning these three minor issues:

1. **Zero-Width Spaces (`\u200b`):**
   * Detected in **2 questions** and **4 answers**.
   * **Action:** Strip or normalize `\u200b` characters so your tokenizer processes Khmer words consistently.
2. **Original Website Typos:**
   * Smart's website itself contains a few typos that were scraped as-is (for example, `មិនស៊ីថ្មលឿនទតេ` instead of `ទេ`, and repeated words like `មុនមុន`).
   * **Action:** Do a quick proofread to prevent the model from learning typos.
3. **Conflicting Answer (Row 32):**
   * Question: *"តើគំរោងបច្ចុប្បន្នរបស់ខ្ញុំនឹងអាចប្រើ5Gបានឬទេ?"*
   * Issue: The answer contradicts itself—the first sentence states that `ស្មាតល្អ` includes 5G, while the last sentence states that `Smart ល្អ!` does **not** include 5G.
   * **Action:** Manually edit and resolve this contradiction in `smart_faq.csv` or `smart_faq.jsonl` before training.

---

## 5. Practical Note for Fine-Tuning

At **53 rows**, this dataset is ideal for:
* Testing your end-to-end fine-tuning pipeline.
* Building a **RAG (Retrieval-Augmented Generation)** knowledge base.

For strong general Khmer LLM fine-tuning results, you will want to combine this file with additional Khmer Q&A datasets.