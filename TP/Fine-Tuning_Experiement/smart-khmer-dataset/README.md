# Smart Cambodia Khmer FAQ Scraper

A Python web scraping project that extracts Khmer questions and answers from the [Smart Cambodia FAQ website](https://www.smart.com.kh/km/faqs) and saves them as JSON, JSONL, and CSV datasets for future LLM fine-tuning.

## 1. Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- Playwright (Chromium)

## 2. Project Setup

Clone the repository or navigate to the project directory:

```bash
cd smart-khmer-dataset
```

Create a virtual environment and install dependencies:

```bash
uv pip install -r requirements.txt
```

Install the Chromium browser:

```bash
uv run playwright install chromium
```

## 3. Run the Scraper

Execute the Python script:

```bash
uv run python scraper.py
```

The browser will open automatically and begin scraping the FAQ website.

## 4. Output

After successful execution, the extracted datasets will be saved in the `data/` directory.

```text
data/
├── smart_faq.json
├── smart_faq.jsonl
└── smart_faq.csv
```

| File | Description |
|---|---|
| `smart_faq.json` | Complete structured Q&A dataset |
| `smart_faq.jsonl` | Q&A dataset for fine-tuning preparation |
| `smart_faq.csv` | Dataset for inspection using Excel or Pandas |

## 5. Dependencies

Project dependencies are managed using `uv` and recorded in `pyproject.toml` and `uv.lock`.

To add a new dependency:

```bash
uv add package_name
```

To synchronize dependencies:

```bash
uv sync
```

---

**Note:** Ensure you have permission to reuse the website's content for model training. Always inspect the extracted Q&A records before using them for fine-tuning.