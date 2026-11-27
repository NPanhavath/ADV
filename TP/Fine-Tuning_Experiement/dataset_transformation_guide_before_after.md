# Dataset Transformation Guide: From Raw CSV to Gemma-3 Training Tokens

This document explains how your Khmer banking Q&A dataset (`dataasilida_cleaned.csv`, 521 rows) is cleaned, structured, and prepared before fine-tuning **`gemma-3-4b-it`** in `Gemma3_(4B).ipynb`.

## High-Level Pipeline Overview

| Stage | Format | What Happens | Why It Matters |
| :--- | :--- | :--- | :--- |
| **1. Raw CSV** | Uncleaned `.csv` file | Quoted header (`"input,output"`) + 7 rows with question and answer merged in one column | `pandas` would misread the file as 1 column instead of 2 |
| **2. Cleaned Table** | `pandas.DataFrame` $\rightarrow$ `DatasetDict` | Fixes header in RAM via `io.StringIO` and splits merged Q&A rows at `?` | Separates every example into clean `input` and `output` pairs |
| **3. Chat Template** | Formatted string (`text` column) | Wraps each pair with Gemma-3 turn tags (`<start_of_turn>user` / `model`) | Teaches the LLM who is speaking and when to stop generating |
| **4. Loss Masking** | Token IDs (`input_ids` & `labels`) | Masks user questions with `-100` so loss is only computed on model replies | Focuses 100% of training on generating accurate Khmer answers |

---

## Stage 1: Before Cleaning (Raw `dataasilida_cleaned.csv`)

### What the data looks like

In the raw CSV file on Google Drive, two formatting issues exist:

1. **Quoted Header:** Line 1 is wrapped in double quotes (`"input,output"`), causing `pd.read_csv()` to treat the entire header as a single column name.
2. **Unsplit Q&A Rows:** In 7 rows, both the Khmer question and answer are stored together inside the `input` column, leaving `output` empty (`NaN`).

```text
"input,output"
តើប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា ជាអ្វី,ប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា គឺជាប័ណ្ណ ឬកាតអេឡិចត្រូនិក បោះផ្សាយដោយ ធនាគារ អេស៊ីលីដា ភីអិលស៊ី សម្រាប់ផ្តល់ជូនអតិថិជនក្នុងការធ្វើប្រតិបត្តិការតាមរយៈ E-Commerce ម៉ាស៊ីនឆូតកាត (POS) ម៉ាស៊ីនអេធីអឹម (ATM) ដែលមានបិទស្លាកសញ្ញា ចេស៊ីប៊ី នៅទូទាំងប្រទេស និងពាសពេញពិភពលោក ដោយធ្វើការទូទាត់សាច់ប្រាក់ចេញពីគណនីរបស់ម្ចាស់ប័ណ្ណដែលមាននៅធនាគារ អេស៊ីលីដា។
"តើសេវាធនាគារតាមទូរស័ព្ទមានអត្ថប្រយោជន៍អ្វីខ្លះ? អតិថិជនអាចពិនិត្យសមតុល្យ និងផ្ទេរប្រាក់បានគ្រប់ពេលវេលា។",
```

*(Notice line 3 has the question and answer combined before the trailing comma, leaving the `output` column blank.)*

---

## Stage 2: After Cleaning (`io.StringIO` + Regex Split)

### How the code transforms it

1. `lines[0] = "input,output\n"` replaces the quoted header in memory.
2. `io.StringIO("".join(lines))` lets `pd.read_csv()` parse the corrected lines directly from RAM without saving a temporary file.
3. `df.loc[mask, "input"].str.split(r"(?<=\?)\s*,?\s*", n=1, expand=True)` finds the 7 rows where `output` is `NaN`, splits the text right after the `?` mark, and moves the answer into `output`.

### What the data looks like after Stage 2

Every row is now cleanly separated into two fields inside `dataset["train"]`:

```json
[
  {
    "input": "តើប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា ជាអ្វី",
    "output": "ប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា គឺជាប័ណ្ណ ឬកាតអេឡិចត្រូនិក បោះផ្សាយដោយ ធនាគារ អេស៊ីលីដា ភីអិលស៊ី សម្រាប់ផ្តល់ជូនអតិថិជនក្នុងការធ្វើប្រតិបត្តិការតាមរយៈ E-Commerce ម៉ាស៊ីនឆូតកាត (POS) ម៉ាស៊ីនអេធីអឹម (ATM) ដែលមានបិទស្លាកសញ្ញា ចេស៊ីប៊ី នៅទូទាំងប្រទេស និងពាសពេញពិភពលោក ដោយធ្វើការទូទាត់សាច់ប្រាក់ចេញពីគណនីរបស់ម្ចាស់ប័ណ្ណដែលមាននៅធនាគារ អេស៊ីលីដា។"
  },
  {
    "input": "តើត្រូវមានលក្ខខណ្ឌតម្រូវអ្វីខ្លះ សម្រាប់ការស្នើសុំបង្កើតប័ណ្ណនិម្មិតតាមសេវាអេស៊ីលីដាម៉ូបាល",
    "output": "អតិថិជនត្រូវមានគណនីប្រភព (គណនីធនាគារ) ជាប្រាក់ដុល្លារអាមេរិក ដែលបានភ្ជាប់ជាមួយសេវាអេ-ស៊ីលីដាម៉ូបាល។ \n ត្រូវបម្រុងសមតុល្យគណនីឲ្យបានគ្រប់គ្រាន់ រាល់ពេលបង្កើតប័ណ្ណ និងពេលទូទាត់ថ្លៃទំនិញ-សេវាកម្ម ។"
  }
]
```

---

## Stage 3: Applying the Gemma-3 Chat Template (`formatting_prompts_func`)

Language models cannot read two separate spreadsheet columns (`input` and `output`) during fine-tuning—they read **one continuous sequence of text** structured with special turn markers.

### Line-by-Line Code Breakdown

* **`for instruction, output in zip(...)`**: Loops through each question (`input`) and answer (`output`) pair together.
* **`instruction.strip(" ")`**: Removes any extra spaces at the start or end of the Khmer question before formatting.
* **`messages = [...]`**: Organizes each pair into a standard two-turn chat list (`user` followed by `assistant`). Even though the dictionary uses `"role": "assistant"`, Gemma 3's chat template automatically translates `"assistant"` into Gemma's native `<start_of_turn>model` tag.
* **`tokenizer.apply_chat_template(..., add_generation_prompt=False, tokenize=False)`**:
  * **`tokenize=False`**: Keeps the result as readable Khmer text (instead of token ID numbers) so you can inspect it before training.
  * **`add_generation_prompt=False`**: Avoids adding an empty `<start_of_turn>model` prompt at the very end because the assistant's answer is already included for training.

### Before, Intermediate, and After Applying `formatting_prompts_func` (Row 0)

#### 1. Before (`dataset['train'][0]`)
Your dataset has **2 columns** (`input` and `output`) stored as separate plain strings:

```python
{
  "input": "តើប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា ជាអ្វី",
  "output": "ប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា គឺជាប័ណ្ណ ឬកាតអេឡិចត្រូនិក បោះផ្សាយដោយ ធនាគារ អេស៊ីលីដា ភីអិលស៊ី សម្រាប់ផ្តល់ជូនអតិថិជនក្នុងការធ្វើប្រតិបត្តិការតាមរយៈ E-Commerce ម៉ាស៊ីនឆូតកាត (POS) ម៉ាស៊ីនអេធីអឹម (ATM) ដែលមានបិទស្លាកសញ្ញា ចេស៊ីប៊ី នៅទូទាំងប្រទេស និងពាសពេញពិភពលោក ដោយធ្វើការទូទាត់សាច់ប្រាក់ចេញពីគណនីរបស់ម្ចាស់ប័ណ្ណដែលមាននៅធនាគារ អេស៊ីលីដា។"
}
```

#### 2. Inside the Function (Intermediate `messages` List)
For each row, the loop pairs `input` and `output` into a standard chat list:

```python
messages = [
  {"role": "user", "content": "តើប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា ជាអ្វី"},
  {"role": "assistant", "content": "ប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា គឺជាប័ណ្ណ ឬកាតអេឡិចត្រូនិក បោះផ្សាយដោយ ធនាគារ អេស៊ីលីដា ភីអិលស៊ី សម្រាប់ផ្តល់ជូនអតិថិជនក្នុងការធ្វើប្រតិបត្តិការតាមរយៈ E-Commerce ម៉ាស៊ីនឆូតកាត (POS) ម៉ាស៊ីនអេធីអឹម (ATM) ដែលមានបិទស្លាកសញ្ញា ចេស៊ីប៊ី នៅទូទាំងប្រទេស និងពាសពេញពិភពលោក ដោយធ្វើការទូទាត់សាច់ប្រាក់ចេញពីគណនីរបស់ម្ចាស់ប័ណ្ណដែលមាននៅធនាគារ អេស៊ីលីដា។"}
]
```

#### 3. After (`dataset['train']['text'][0]`)
After running `dataset.map(formatting_prompts_func, batched=True)`, a **3rd column** named `"text"` is added with the full Gemma-3 prompt string:

```text
<bos><start_of_turn>user
តើប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា ជាអ្វី<end_of_turn>
<start_of_turn>model
ប័ណ្ណឥណពន្ធចេស៊ីប៊ី អេស៊ីលីដា ធម្មតា គឺជាប័ណ្ណ ឬកាតអេឡិចត្រូនិក បោះផ្សាយដោយ ធនាគារ អេស៊ីលីដា ភីអិលស៊ី សម្រាប់ផ្តល់ជូនអតិថិជនក្នុងការធ្វើប្រតិបត្តិការតាមរយៈ E-Commerce ម៉ាស៊ីនឆូតកាត (POS) ម៉ាស៊ីនអេធីអឹម (ATM) ដែលមានបិទស្លាកសញ្ញា ចេស៊ីប៊ី នៅទូទាំងប្រទេស និងពាសពេញពិភពលោក ដោយធ្វើការទូទាត់សាច់ប្រាក់ចេញពីគណនីរបស់ម្ចាស់ប័ណ្ណដែលមាននៅធនាគារ អេស៊ីលីដា។<end_of_turn>
```

*(Note: Because `add_generation_prompt=False` was used, the string stops right after `<end_of_turn>` instead of adding another `<start_of_turn>model` at the very end.)*

---

## Stage 4: After Tokenization & Loss Masking (`train_on_responses_only`)

### How the code transforms it

1. **Tokenization:** `SFTTrainer` converts the `"text"` string into numeric token IDs (`input_ids`) and automatically removes duplicate `<bos>` tokens.
2. **Response-Only Masking:** `train_on_responses_only(...)` replaces every token ID in the `user` prompt with `-100` inside the `labels` array. PyTorch ignores `-100` when calculating training loss, meaning the model is only graded on how well it predicts the `model` response.

### What the data looks like after Stage 4 (Row 100 Comparison)

**1. `input_ids` (What the model reads as context):**

```text
<bos><start_of_turn>user
តើត្រូវមានលក្ខខណ្ឌតម្រូវអ្វីខ្លះ សម្រាប់ការស្នើសុំបង្កើតប័ណ្ណនិម្មិតតាមសេវាអេស៊ីលីដាម៉ូបាល<end_of_turn>
<start_of_turn>model
អតិថិជនត្រូវមានគណនីប្រភព (គណនីធនាគារ) ជាប្រាក់ដុល្លារអាមេរិក ដែលបានភ្ជាប់ជាមួយសេវាអេ-ស៊ីលីដាម៉ូបាល។ \n ត្រូវបម្រុងសមតុល្យគណនីឲ្យបានគ្រប់គ្រាន់ រាល់ពេលបង្កើតប័ណ្ណ និងពេលទូទាត់ថ្លៃទំនិញ-សេវាកម្ម ។<end_of_turn>
```

**2. `labels` (What the model is actually trained/graded on — masked tokens shown as spaces):**

```text
                                                  អតិថិជនត្រូវមានគណនីប្រភព (គណនីធនាគារ) ជាប្រាក់ដុល្លារអាមេរិក ដែលបានភ្ជាប់ជាមួយសេវាអេ-ស៊ីលីដាម៉ូបាល។ \n ត្រូវបម្រុងសមតុល្យគណនីឲ្យបានគ្រប់គ្រាន់ រាល់ពេលបង្កើតប័ណ្ណ និងពេលទូទាត់ថ្លៃទំនិញ-សេវាកម្ម ។<end_of_turn> 
```