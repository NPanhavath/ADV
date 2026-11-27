# Smart Cambodia FAQ Scraper – Khmer Q&A Dataset

## 1. Project Overview

### Project Description

This project aims to collect Khmer-language Question–Answer (Q&A) data from the official Smart Cambodia FAQ website.

Source website: https://www.smart.com.kh/km/faqs

The collected data will be used to prepare a Khmer-language dataset for Large Language Model (LLM) fine-tuning.

The main objective is to extract questions and their corresponding answers from the website and transform them into a structured dataset.

### Project Objectives

1. Automatically access the Smart Cambodia FAQ website.
2. Extract Khmer questions and answers.
3. Clean and normalize the extracted text.
4. Remove duplicate and empty records.
5. Export the dataset into JSON, JSONL, and CSV formats.
6. Prepare structured Q&A data for future LLM fine-tuning.

### Expected Dataset Format

The primary dataset uses two fields:

| Field | Description |
|---|---|
| `input` | Khmer question |
| `output` | Corresponding Khmer answer |

Example:

```json
{
    "input": "តើ Smart 5G គឺជាអ្វី?",
    "output": "ចម្លើយដែលបានស្រង់ចេញពីគេហទំព័រ Smart Cambodia។"
}
```

The example answer above is illustrative, not an actual scraped answer.

---

## 2. Project Architecture

### Folder Structure

```text
smart-khmer-dataset/
│
├── .venv/
│
├── data/
│   ├── smart_faq.json
│   ├── smart_faq.jsonl
│   └── smart_faq.csv
│
├── smart_faq_scraper.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

### Explanation of Each File

| File / Folder | Purpose |
|---|---|
| `.venv/` | Python virtual environment |
| `data/` | Stores the extracted datasets |
| `smart_faq_scraper.py` | Main web scraping script |
| `requirements.txt` | Lists Python dependencies |
| `pyproject.toml` | Project configuration and dependencies managed by uv |
| `uv.lock` | Locks exact dependency versions |
| `README.md` | Project documentation |

---

## 3. Technologies and Libraries

The project uses Python and several libraries for web scraping and data processing.

### 3.1 Playwright

**Purpose:** Browser automation and dynamic website scraping.

Playwright allows Python to control a real browser, such as Chromium.

In this project, Playwright is responsible for:

- Opening the Smart FAQ website.
- Waiting for website content to load.
- Finding FAQ questions.
- Clicking questions to expand their answers.
- Extracting visible text from HTML elements.

Import:

```python
from playwright.sync_api import sync_playwright
```

Why Playwright?

Some websites load content dynamically using JavaScript. Traditional HTTP requests may retrieve the initial HTML without the answers.

Playwright can interact with the rendered page.

### 3.2 Pandas

**Purpose:** Data processing and CSV export.

Pandas provides DataFrame structures for handling tabular data.

In this project:

```python
import pandas as pd
```

It is used to convert the collected records into a CSV file.

```python
pd.DataFrame(unique_records).to_csv(
    OUTPUT_DIR / "smart_faq.csv",
    index=False,
    encoding="utf-8-sig"
)
```

The `utf-8-sig` encoding helps Excel recognize Khmer Unicode text.

### 3.3 JSON

**Purpose:** Structured dataset storage.

Python provides a built-in JSON library.

```python
import json
```

It allows us to convert Python dictionaries into JSON format.

```python
json.dump(
    unique_records,
    f,
    ensure_ascii=False,
    indent=2
)
```

Important parameters:

- `ensure_ascii=False`: Preserves Khmer Unicode characters instead of converting them into Unicode escape sequences.
- `indent=2`: Makes the JSON file easier to read.

### 3.4 Regular Expressions (re)

**Purpose:** Text cleaning and pattern matching.

```python
import re
```

Regular expressions help identify Khmer question patterns and normalize whitespace.

For example:

```python
re.sub(r"\s+", " ", text)
```

This replaces repeated whitespace with a single space.

### 3.5 Pathlib

**Purpose:** File and directory management.

```python
from pathlib import Path
```

Instead of manually constructing file paths, pathlib provides a convenient way to manage directories.

Example:

```python
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)
```

This creates the `data` folder if it does not already exist.

### 3.6 Time

**Purpose:** Introduce a short delay between scraping operations.

```python
import time
```

Example:

```python
time.sleep(0.2)
```

This adds a 0.2-second delay between question extraction operations.

It also helps avoid sending interactions too quickly.

---

## 4. Code Explanation – Step by Step

### Step 1: Import Libraries

```python
import json
import re
import time
import pandas as pd
from pathlib import Path
from playwright.sync_api import sync_playwright
```

We import all required libraries before executing the scraping process.

Each library has a specific responsibility:

- `json`: Save structured data.
- `re`: Clean and identify text patterns.
- `time`: Control execution delays.
- `pandas`: Export data into CSV.
- `Path`: Manage directories and file paths.
- `sync_playwright`: Automate Chromium.

### Step 2: Define Configuration

```python
URL = "https://www.smart.com.kh/km/faqs"

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

records = []
```

Explanation:

**URL**

Stores the target website address.

**OUTPUT_DIR**

Defines where the extracted datasets will be saved.

**mkdir(exist_ok=True)**

Creates the output folder if it does not exist.

**records**

An empty Python list used to store extracted Q&A records.

Each record will be represented as a Python dictionary.

### Step 3: Define the Khmer Question Pattern

```python
QUESTION_PATTERN = re.compile(
    r"^(តើ|ហេតុអ្វី|ហេតុអី|ពេលណា|នៅពេលណា|ដោយរបៀបណា)"
)
```

This regular expression attempts to identify Khmer questions based on common question-opening expressions.

| Khmer expression | Approximate English meaning |
|---|---|
| តើ | Whether / question marker |
| ហេតុអ្វី | Why |
| ហេតុអី | Why (alternative spelling) |
| ពេលណា | When |
| នៅពេលណា | At what time |
| ដោយរបៀបណា | How |

The `^` symbol means that the matching expression must appear at the beginning of the text.

**Important limitation:** Not every Khmer question starts with these expressions. This is a heuristic, not a complete Khmer question classifier.

### Step 4: Create the Text Cleaning Function

```python
def clean_text(text):
    """Clean whitespace without damaging Khmer Unicode."""

    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()
```

This function prepares the extracted text for dataset storage.

Explanation:

**1. Replace non-breaking spaces**

```python
text.replace("\xa0", " ")
```

Some websites use non-breaking spaces instead of regular spaces.

We replace them with normal spaces.

**2. Normalize whitespace**

```python
re.sub(r"\s+", " ", text)
```

This replaces multiple spaces, tabs, and line breaks with a single space.

**3. Remove leading and trailing spaces**

```python
text.strip()
```

This removes unnecessary whitespace at the beginning and end.

Importantly, the function does not translate, tokenize, or remove Khmer characters.

### Step 5: Extract Answers

```python
def extract_answer(page, question_locator, question):
```

This function attempts to retrieve the answer associated with a question.

It receives three parameters:

| Parameter | Description |
|---|---|
| `page` | Current Playwright browser page |
| `question_locator` | HTML element containing the question |
| `question` | Extracted question text |

First, scroll to the question:

```python
question_locator.scroll_into_view_if_needed()
```

Then click it:

```python
question_locator.click(timeout=3000)
```

This attempts to expand the FAQ section.

Wait for the page to update:

```python
page.wait_for_timeout(500)
```

Next, execute JavaScript inside the browser:

```python
result = question_locator.evaluate("""
    (el) => {
        let node = el;

        for (let i = 0; i < 7 && node; i++) {
            const text = node.innerText || "";

            if (text.length > (el.innerText || "").length + 5) {
                return text;
            }

            node = node.parentElement;
        }

        return "";
    }
""")
```

This JavaScript:

1. Starts from the question element.
2. Examines its parent HTML elements.
3. Checks whether a parent contains more text than the question itself.
4. Returns the first suitable combined text.

The purpose is to find an HTML container containing both the question and its answer.

Then:

```python
result = clean_text(result)
```

Cleans the extracted text.

The script attempts to remove the question from the combined text:

```python
if result.startswith(question):
    answer = clean_text(result[len(question):])
else:
    answer = ""
```

Finally, it checks whether the answer is empty or appears to be another question.

**Important:** This extraction method is heuristic. If the website uses a different HTML structure, the answer extraction logic must be adjusted. It should be validated against the actual website DOM before trusting the resulting dataset.

### Step 6: Launch Chromium

```python
with sync_playwright() as p:

    browser = p.chromium.launch(headless=False)

    page = browser.new_page(
        locale="km-KH",
        viewport={"width": 1440, "height": 1000}
    )
```

This starts a Chromium browser.

Parameters:

| Parameter | Explanation |
|---|---|
| `headless=False` | Displays the browser window |
| `locale="km-KH"` | Sets the browser locale to Khmer |
| `viewport` | Sets the browser window dimensions |

Using `headless=False` is useful during development because you can visually inspect what the scraper is doing.

Once the scraper is working correctly, you can consider using `headless=True`.

### Step 7: Open the Website

```python
page.goto(
    URL,
    wait_until="domcontentloaded",
    timeout=60000
)

page.wait_for_timeout(5000)
```

The browser navigates to the Smart FAQ website.

`domcontentloaded` waits until the initial HTML document has been parsed.

The additional five-second wait gives the website time to render dynamically loaded content.

### Step 8: Identify FAQ Categories

```python
category_names = [
    "General",
    "5G Mobile",
    "5G for B2B"
]
```

These are the categories the original scraper attempts to visit.

The script then searches for category buttons:

```python
tab = page.get_by_role(
    "button",
    name=category,
    exact=True
)
```

If the button exists:

```python
tab.first.click(timeout=3000)
page.wait_for_timeout(1500)
```

It clicks the category and waits for its content to load.

**Note:** These category names and button roles are assumptions in the original script. They must match the actual website. If the site uses Khmer labels, links, or different button structures, the selectors should be updated.

### Step 9: Find Possible Questions

```python
selector = (
    "button, [role='button'], summary, "
    "[aria-expanded], h3, h4, "
    "[class*='question'], [class*='faq']"
)
```

This CSS selector searches for common HTML elements that might contain FAQ questions.

| Selector | Purpose |
|---|---|
| `button` | HTML buttons |
| `[role='button']` | Elements acting as buttons |
| `summary` | Expandable HTML disclosure headings |
| `[aria-expanded]` | Elements with expandable state |
| `h3`, `h4` | Heading elements |
| `[class*='question']` | Elements with question-related class names |
| `[class*='faq']` | Elements with FAQ-related class names |

Next:

```python
elements = page.locator(selector)
```

This creates a Playwright locator for matching HTML elements.

The script loops through the matching elements:

```python
for i in range(elements.count()):
```

It extracts their visible text:

```python
text = clean_text(
    element.inner_text(timeout=1000)
)
```

Then checks whether the text:

- Is not empty.
- Has fewer than 300 characters.
- Starts with one of the Khmer question patterns.

Matching questions are stored in a list.

Finally:

```python
questions = list(dict.fromkeys(questions))
```

This removes duplicate question strings while preserving their original order.

### Step 10: Extract Question–Answer Pairs

For each question:

```python
for question in questions:
```

The script searches the current page again to find the matching HTML element.

It then calls:

```python
answer = extract_answer(
    page,
    matched,
    question
)
```

If an answer is successfully extracted, the script creates a dictionary:

```python
record = {
    "input": question,
    "output": answer,
    "category": category,
    "source": URL
}
```

The dictionary is appended to the records list:

```python
records.append(record)
```

This is the central part of the project.

It transforms website content into structured Q&A data.

### Step 11: Remove Duplicate Records

After scraping:

```python
unique_records = []
seen = set()
```

The script creates:

- `unique_records`: Stores unique Q&A pairs.
- `seen`: Tracks previously collected pairs.

Then:

```python
for item in records:

    key = (item["input"], item["output"])

    if key not in seen:
        seen.add(key)
        unique_records.append(item)
```

This prevents identical question–answer pairs from appearing multiple times.

Note that the original code checks duplicates using both question and answer. It does not guarantee that every question is unique if the answers differ.

### Step 12: Export JSON

```python
with open(
    OUTPUT_DIR / "smart_faq.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        unique_records,
        f,
        ensure_ascii=False,
        indent=2
    )
```

JSON stores the complete dataset as a structured array of dictionaries.

It preserves all four fields:

- `input`
- `output`
- `category`
- `source`

### Step 13: Export JSONL

```python
with open(
    OUTPUT_DIR / "smart_faq.jsonl",
    "w",
    encoding="utf-8"
) as f:

    for item in unique_records:

        json.dump(
            {
                "input": item["input"],
                "output": item["output"]
            },
            f,
            ensure_ascii=False
        )

        f.write("\n")
```

JSONL means JSON Lines.

Unlike a regular JSON file, each line contains one independent JSON object.

Example:

```json
{"input":"តើសំណួរទី១ជាអ្វី?","output":"ចម្លើយទី១"}
{"input":"តើសំណួរទី២ជាអ្វី?","output":"ចម្លើយទី២"}
{"input":"តើសំណួរទី៣ជាអ្វី?","output":"ចម្លើយទី៣"}
```

JSONL is useful for machine-learning pipelines because records can be processed one line at a time.

The current JSONL export intentionally keeps only `input` and `output`, excluding the category and source metadata.

### Step 14: Export CSV

```python
pd.DataFrame(unique_records).to_csv(
    OUTPUT_DIR / "smart_faq.csv",
    index=False,
    encoding="utf-8-sig"
)
```

Pandas converts the records into a tabular dataset.

The resulting CSV can be inspected using:

- Microsoft Excel
- Google Sheets
- Pandas
- Other data analysis tools

The `utf-8-sig` encoding helps Excel display Khmer text correctly.

### Step 15: Display the Results

```python
print("\n========== SCRAPING COMPLETE ==========")
print("Total records:", len(unique_records))
print("Output directory:", OUTPUT_DIR.resolve())
```

This displays the total number of unique records and the output folder location.

---

## 5. Complete Scraping Flowchart

The following flowchart describes the overall execution process.

```mermaid
flowchart TD
    A([Start]) --> B[Import Python Libraries]
    B --> C[Define Website URL and Output Directory]
    C --> D[Initialize Empty Records List]
    D --> E[Launch Chromium using Playwright]
    E --> F[Open Smart Cambodia FAQ Website]
    F --> G[Wait for Website Content to Load]

    G --> H[Identify FAQ Categories]
    H --> I[Select a FAQ Category]
    I --> J[Find Possible Question Elements]

    J --> K[Extract Question Text]
    K --> L{Matches Khmer Question Pattern?}

    L -- No --> M[Skip Element]
    L -- Yes --> N[Store Question]

    M --> O{More Elements?}
    N --> O

    O -- Yes --> K
    O -- No --> P[Remove Duplicate Questions]

    P --> Q[Find Matching Question Element]
    Q --> R[Click Question to Expand]
    R --> S[Extract Parent Element Text]
    S --> T[Clean Extracted Text]
    T --> U[Separate Question and Answer]

    U --> V{Valid Answer Found?}
    V -- No --> W[Skip Record]
    V -- Yes --> X[Create Q&A Dictionary]

    W --> Y{More Questions?}
    X --> Y

    Y -- Yes --> Q
    Y -- No --> Z{More Categories?}

    Z -- Yes --> I
    Z -- No --> AA[Close Browser]

    AA --> AB[Remove Duplicate Q&A Records]
    AB --> AC[Export JSON]
    AC --> AD[Export JSONL]
    AD --> AE[Export CSV]
    AE --> AF[Display Scraping Summary]
    AF --> AG([End])
```

---

## 6. Dataset Output Comparison

The scraper generates three output formats.

| Format | File | Main Purpose |
|---|---|---|
| JSON | `smart_faq.json` | Complete structured dataset |
| JSONL | `smart_faq.jsonl` | Machine-learning dataset preparation |
| CSV | `smart_faq.csv` | Manual inspection and data analysis |

### Which format should you use for fine-tuning?

I recommend keeping all three formats.

However, JSONL is a convenient starting point for preparing your instruction fine-tuning dataset.

The final training format will depend on the model and training framework you choose.

---

## 7. How to Run the Project

### Step 1: Initialize the Project

```powershell
uv init
```

### Step 2: Install Dependencies

```powershell
uv add playwright pandas
```

### Step 3: Install Chromium

```powershell
uv run playwright install chromium
```

### Step 4: Run the Scraper

```powershell
uv run python smart_faq_scraper.py
```

### Step 5: Inspect the Dataset

```python
import pandas as pd

df = pd.read_json("data/smart_faq.json")

print("Dataset shape:", df.shape)

print(df[["input", "output"]].head(10))
```

---

## 8. Data Quality and Validation

Extracting data does not automatically mean that the dataset is suitable for fine-tuning.

Before training, the dataset should be checked.

### 8.1 Check Missing Values

```python
print(df[["input", "output"]].isnull().sum())
```

### 8.2 Check Empty Text

```python
print("Empty questions:", (df["input"].str.strip() == "").sum())

print("Empty answers:", (df["output"].str.strip() == "").sum())
```

### 8.3 Check Duplicate Questions

```python
print(
    "Duplicate questions:",
    df["input"].duplicated().sum()
)
```

### 8.4 Inspect Random Records

```python
print(df[["input", "output"]].sample(
    min(5, len(df)),
    random_state=42
).to_string(index=False))
```

### 8.5 Manually Verify Answers

Check whether:

- The question is actually a question.
- The answer belongs to that question.
- The answer is complete.
- Khmer Unicode is preserved.
- No HTML or navigation text is included.
- No unrelated question is accidentally included in the answer.

Do not start fine-tuning until the extracted records have been validated.

---

## 9. Important Limitations

The current scraper is a first version and uses heuristic extraction.

There are several possible problems:

1. **Website HTML changes:** The CSS selectors might stop working if Smart updates its website.
2. **Question detection:** Some Khmer questions may not match the regular expression.
3. **Answer extraction:** The parent-element text extraction may capture unrelated content.
4. **Category selection:** The category names and button roles must match the actual website.
5. **Dynamic loading:** Some answers might require additional waiting or interaction.
6. **Duplicate records:** Different answers for the same question may still remain.

A successful script execution does not guarantee correct extraction.

For a more reliable production scraper, inspect the actual HTML structure and identify the precise question and answer containers.

Also, respect Smart's website terms, robots.txt guidance, rate limits, and content-reuse permissions before collecting or using the content for model training.

---

## 10. Future Development Roadmap

After successfully collecting the Smart FAQ data, the project can be extended.

```mermaid
flowchart TD
    A[Smart FAQ Website] --> B[Web Scraping]
    B --> C[Raw Khmer Q&A Dataset]
    C --> D[Data Cleaning]
    D --> E[Data Validation]
    E --> F[Remove Duplicates]
    F --> G[Dataset Formatting]
    G --> H[Train / Validation / Test Split]
    H --> I[Instruction Fine-Tuning]
    I --> J[LoRA / QLoRA]
    J --> K[Fine-Tuned Khmer Assistant]
    K --> L[Model Evaluation]
    L --> M[Deployment]
```

### Recommended Future Tasks

| Stage | Task | Purpose |
|---|---|---|
| 1 | Improve scraping accuracy | Extract correct question–answer pairs |
| 2 | Data cleaning | Remove noise and irrelevant content |
| 3 | Data validation | Ensure question-answer correctness |
| 4 | Dataset formatting | Convert to model-specific chat format |
| 5 | Dataset splitting | Separate training, validation, and testing |
| 6 | Fine-tuning | Adapt a pretrained model |
| 7 | Evaluation | Measure Khmer response quality |
| 8 | Deployment | Build a Khmer customer-support chatbot |

---

## 11. Conclusion

This project demonstrates how Python and Playwright can be used to collect Khmer-language FAQ data from a dynamic website.

The collected information is transformed into structured Question–Answer records, where the question is stored in the `input` field and its corresponding answer is stored in the `output` field.

Using JSON, JSONL, and CSV allows the dataset to be reused for data analysis, cleaning, and future machine-learning workflows.

The resulting dataset can serve as an initial source of domain-specific Khmer instruction data for developing a Smart Cambodia customer-support assistant.

**Final objective:** Build a Khmer-language AI assistant capable of understanding customer questions and providing accurate answers using authorized Smart Cambodia FAQ information.