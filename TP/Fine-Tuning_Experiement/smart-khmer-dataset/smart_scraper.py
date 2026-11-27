import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from playwright.sync_api import sync_playwright

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Add new websites here!
SITES = {
    "cellcard": {
        "url": "https://www.cellcard.com.kh/km/support",
        "mode": "multipage",
        "category_url_regex": r"/km/support/category/\d+",
        "article_url_regex": r"/km/support/\d+$",
        "stop_markers": [
            "សំណួរពាក់ព័ន្ធ",
            "តើមានអ្វីឱ្យយើងខ្ញុំជួយបាន?",
        ],
    },
}

QUESTION_PATTERN = re.compile(
    r"^(តើ|ហេតុអ្វី|ហេតុអី|ពេលណា|នៅពេលណា|ដោយរបៀបណា|របៀប)"
)


def clean_text(text: str) -> str:
    """Clean spaces and invisible Khmer characters."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_question(text: str) -> bool:
    """Check if text looks like a Khmer FAQ question."""
    if not text or len(text) > 300:
        return False
    return bool(QUESTION_PATTERN.match(text) or text.endswith("?"))


# ---------------- MODE 1: ACCORDION (e.g., Smart) ----------------
def extract_accordion_answer(page, locator, question: str) -> str:
    try:
        locator.scroll_into_view_if_needed()
        locator.click(timeout=3000)
        page.wait_for_timeout(500)

        result = locator.evaluate("""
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

        result = clean_text(result)
        if result.startswith(question):
            answer = clean_text(result[len(question):])
        else:
            answer = ""

        if not answer or is_question(answer):
            return ""
        return answer
    except Exception:
        return ""


def scrape_accordion_site(page, config: dict) -> list[dict]:
    url = config["url"]
    categories = config.get("categories") or ["Default"]
    selector = (
        "button, [role='button'], summary, "
        "[aria-expanded], h3, h4, "
        "[class*='question'], [class*='faq']"
    )

    records = []
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(4000)

    for category in categories:
        if category != "Default":
            tab = page.get_by_role("button", name=category, exact=True)
            if tab.count() == 0:
                print(f"Skipping missing category: {category}")
                continue
            tab.first.click(timeout=3000)
            page.wait_for_timeout(1500)

        print(f"\nScraping category: {category}")
        elements = page.locator(selector)
        questions = []

        for i in range(elements.count()):
            try:
                text = clean_text(elements.nth(i).inner_text(timeout=1000))
                if is_question(text):
                    questions.append(text)
            except Exception:
                continue

        questions = list(dict.fromkeys(questions))
        print(f"Found {len(questions)} questions.")

        for question in questions:
            candidates = page.locator(selector)
            matched = None
            for i in range(candidates.count()):
                try:
                    text = clean_text(candidates.nth(i).inner_text(timeout=500))
                    if text == question:
                        matched = candidates.nth(i)
                        break
                except Exception:
                    continue

            if not matched:
                continue

            answer = extract_accordion_answer(page, matched, question)
            if answer:
                records.append({
                    "input": question,
                    "output": answer,
                    "category": category,
                    "source": url,
                })
                print("SUCCESS:", question[:60])
            time.sleep(0.2)

    return records


# ---------------- MODE 2: MULTIPAGE (e.g., Cellcard) ----------------
def get_matching_links(page, base_url: str, pattern: str) -> list[tuple[str, str]]:
    """Collect (full_url, link_text) pairs matching a regex pattern."""
    regex = re.compile(pattern)
    raw_links = page.eval_on_selector_all(
        "a[href]",
        "els => els.map(e => ({href: e.getAttribute('href'), text: e.innerText || ''}))"
    )

    found = []
    seen = set()
    for item in raw_links:
        full_url = urljoin(base_url, item["href"]).split("#")[0].rstrip("/")
        if regex.search(full_url) and full_url not in seen:
            seen.add(full_url)
            found.append((full_url, clean_text(item["text"])))
    return found


def scrape_multipage_site(page, config: dict) -> list[dict]:
    base_url = config["url"]
    cat_regex = config["category_url_regex"]
    art_regex = config["article_url_regex"]
    stop_markers = config.get("stop_markers", [])

    records = []
    page.goto(base_url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(4000)

    # Step 1: Collect category links (or treat main page as the only category)
    category_links = get_matching_links(page, base_url, cat_regex)
    if not category_links:
        category_links = [(base_url, "General")]

    print(f"Found {len(category_links)} categories.")

    # Step 2: Visit each category to collect question page URLs
    article_jobs = []
    seen_articles = set()

    for cat_url, cat_name in category_links:
        print(f"\nScanning category: {cat_name or cat_url}")
        page.goto(cat_url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)

        links = get_matching_links(page, cat_url, art_regex)
        for art_url, _ in links:
            if art_url not in seen_articles:
                seen_articles.add(art_url)
                article_jobs.append((art_url, cat_name or "General"))

    print(f"\nFound {len(article_jobs)} FAQ pages to scrape.")

    # Step 3: Visit each question page and extract Q&A
    for art_url, cat_name in article_jobs:
        try:
            page.goto(art_url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(1500)

            heading = page.locator("main h1, article h1, h1").first
            if heading.count() == 0:
                continue

            question = clean_text(heading.inner_text(timeout=2000))

            # Grab main container text (fallback to body if no <main>)
            container = page.locator("main, article").first
            if container.count() == 0:
                container = page.locator("body")

            full_text = clean_text(container.inner_text(timeout=3000))

            # Keep only the text after the question heading
            if question in full_text:
                answer = full_text.split(question, 1)[1]
            else:
                answer = full_text

            # Cut off "Related Questions" or footer prompts
            for marker in stop_markers:
                if marker in answer:
                    answer = answer.split(marker, 1)[0]

            answer = clean_text(answer)

            if question and answer:
                records.append({
                    "input": question,
                    "output": answer,
                    "category": cat_name,
                    "source": art_url,
                })
                print("SUCCESS:", question[:60])
            else:
                print("EMPTY ANSWER:", art_url)

            time.sleep(0.3)

        except Exception as e:
            print(f"FAILED {art_url}: {e}")

    return records


# ---------------- SAVE & RUNNER ----------------
def save_dataset(site_name: str, records: list[dict]):
    """Deduplicate by question and save JSON, JSONL, and CSV."""
    unique_records = []
    seen_questions = set()

    for item in records:
        if item["input"] not in seen_questions:
            seen_questions.add(item["input"])
            unique_records.append(item)

    if not unique_records:
        print(f"No records collected for {site_name}.")
        return

    json_path = OUTPUT_DIR / f"{site_name}_faq.json"
    jsonl_path = OUTPUT_DIR / f"{site_name}_faq.jsonl"
    csv_path = OUTPUT_DIR / f"{site_name}_faq.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(unique_records, f, ensure_ascii=False, indent=2)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for item in unique_records:
            json.dump(
                {"input": item["input"], "output": item["output"]},
                f,
                ensure_ascii=False,
            )
            f.write("\n")

    pd.DataFrame(unique_records).to_csv(
        csv_path, index=False, encoding="utf-8-sig"
    )

    print(f"\nSaved {len(unique_records)} clean records -> {jsonl_path}")


def run_scraper(target: str):
    site_names = list(SITES.keys()) if target == "all" else [target]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page(
            locale="km-KH",
            viewport={"width": 1440, "height": 1000},
        )

        for name in site_names:
            if name not in SITES:
                print(f"Unknown site '{name}'. Choose from: {list(SITES.keys())}")
                continue

            config = SITES[name]
            print(f"\n========== SCRAPING: {name.upper()} ==========")

            if config["mode"] == "accordion":
                records = scrape_accordion_site(page, config)
            elif config["mode"] == "multipage":
                records = scrape_multipage_site(page, config)
            else:
                raise ValueError(f"Unknown mode: {config['mode']}")

            save_dataset(name, records)

        browser.close()


if __name__ == "__main__":
    # Usage: uv run python dynamic_scraper.py cellcard
    target_site = sys.argv[1] if len(sys.argv) > 1 else "cellcard"
    run_scraper(target_site)