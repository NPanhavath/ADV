import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from playwright.sync_api import sync_playwright

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

BASE_URL = "https://www.cellcard.com.kh"

# Cellcard's 6 Khmer support categories + main support page
PAGES_TO_SCAN = {
    "Featured": "https://www.cellcard.com.kh/km/support",
    "Hot FAQs": "https://www.cellcard.com.kh/km/support/category/1",
    "Plans & Services": "https://www.cellcard.com.kh/km/support/category/2",
    "Top Up": "https://www.cellcard.com.kh/km/support/category/3",
    "SIM": "https://www.cellcard.com.kh/km/support/category/4",
    "SIM Registration": "https://www.cellcard.com.kh/km/support/category/5",
    "Devices": "https://www.cellcard.com.kh/km/support/category/6",
}

# Matches both /km/support/25 and /support/25
ARTICLE_ID_REGEX = re.compile(r"/(?:km/|en/)?support/(\d+)(?:[/?#]|$)")
KHMER_CHAR_REGEX = re.compile(r"[\u1780-\u17FF]")

STOP_MARKERS = [
    "សំណួរពាក់ព័ន្ធ",
    "តើមានអ្វីឱ្យយើងខ្ញុំជួយបាន?",
    "ស្វែងរករហ័ស",
    "Our Cookies Policy",
]


def clean_text(text: str) -> str:
    """Clean spaces and invisible Khmer characters."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def open_page(page, url: str):
    """Open a page and wait for JS content to finish loading."""
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    try:
        page.wait_for_load_state("networkidle", timeout=10000)
    except Exception:
        page.wait_for_timeout(3000)


def collect_article_ids(page, current_url: str) -> list[str]:
    """Click 'Show all' buttons if present, then extract all FAQ article IDs."""
    # Expand any collapsed lists (e.g., "Show all 19 questions")
    expand_btns = page.locator("button, a").filter(
        has_text=re.compile(r"បង្ហាញ|មើលទាំងអស់|Show all", re.IGNORECASE)
    )
    for i in range(expand_btns.count()):
        try:
            expand_btns.nth(i).click(timeout=1500)
            page.wait_for_timeout(500)
        except Exception:
            pass

    hrefs = page.eval_on_selector_all(
        "a[href]", "els => els.map(e => e.getAttribute('href'))"
    )

    ids = []
    seen = set()
    for href in hrefs:
        if not href:
            continue
        full_url = urljoin(current_url, href)
        match = ARTICLE_ID_REGEX.search(full_url)
        if match:
            art_id = match.group(1)
            if art_id not in seen:
                seen.add(art_id)
                ids.append(art_id)

    # Helpful debug print if a page uses non-<a> links
    if not ids:
        sample = [h for h in hrefs if h and "support" in h][:8]
        print("  Debug (support links found):", sample)

    return ids


def scrape_cellcard() -> list[dict]:
    records = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page(
            locale="km-KH",
            viewport={"width": 1440, "height": 1000},
        )

        # Step 1: Collect all unique FAQ article IDs across categories
        article_jobs = []
        seen_ids = set()

        for category, url in PAGES_TO_SCAN.items():
            print(f"Scanning {category}: {url}")
            try:
                open_page(page, url)
                ids = collect_article_ids(page, url)
                print(f"  -> Found {len(ids)} FAQ links")

                for art_id in ids:
                    if art_id not in seen_ids:
                        seen_ids.add(art_id)
                        km_url = f"{BASE_URL}/km/support/{art_id}"
                        article_jobs.append((km_url, category))
            except Exception as e:
                print(f"  -> Failed to scan {category}: {e}")

        print(f"\nTotal unique Cellcard FAQ pages: {len(article_jobs)}\n")

        # Step 2: Visit each Khmer FAQ page and extract Question + Answer
        for art_url, category in article_jobs:
            try:
                open_page(page, art_url)

                # Get question from h1 (fallback to page title)
                heading = page.locator("main h1, article h1, h1").first
                if heading.count() > 0:
                    question = clean_text(heading.inner_text(timeout=2000))
                else:
                    question = clean_text(page.title().split("|")[0])

                # Get body text from main container
                container = page.locator("main, article").first
                if container.count() == 0:
                    container = page.locator("body")

                full_text = clean_text(container.inner_text(timeout=3000))

                # Keep only text after the question
                if question and question in full_text:
                    answer = full_text.split(question, 1)[1]
                else:
                    answer = full_text

                # Cut off related questions and footer text
                for marker in STOP_MARKERS:
                    if marker in answer:
                        answer = answer.split(marker, 1)[0]

                answer = clean_text(answer)

                # Keep only valid Khmer Q&A records
                if question and answer and KHMER_CHAR_REGEX.search(question + answer):
                    records.append({
                        "input": question,
                        "output": answer,
                        "category": category,
                        "source": art_url,
                    })
                    print("SUCCESS:", question[:65])
                else:
                    print("SKIPPED (empty/non-Khmer):", art_url)

                time.sleep(0.3)

            except Exception as e:
                print(f"FAILED {art_url}: {e}")

        browser.close()

    return records


def save_dataset(records: list[dict]):
    unique_records = []
    seen_questions = set()

    for item in records:
        if item["input"] not in seen_questions:
            seen_questions.add(item["input"])
            unique_records.append(item)

    if not unique_records:
        print("\nNo records collected.")
        return

    with open(OUTPUT_DIR / "cellcard_faq.json", "w", encoding="utf-8") as f:
        json.dump(unique_records, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_DIR / "cellcard_faq.jsonl", "w", encoding="utf-8") as f:
        for item in unique_records:
            json.dump(
                {"input": item["input"], "output": item["output"]},
                f,
                ensure_ascii=False,
            )
            f.write("\n")

    pd.DataFrame(unique_records).to_csv(
        OUTPUT_DIR / "cellcard_faq.csv", index=False, encoding="utf-8-sig"
    )

    print(f"\n========== DONE: Saved {len(unique_records)} records ==========")
    print("Files saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    data = scrape_cellcard()
    save_dataset(data)