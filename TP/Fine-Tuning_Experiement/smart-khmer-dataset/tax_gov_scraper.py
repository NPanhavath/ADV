import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from playwright.sync_api import sync_playwright

OUTPUT_DIR = Path("data")
DEBUG_API_DIR = OUTPUT_DIR / "tax_api_debug"
OUTPUT_DIR.mkdir(exist_ok=True)
DEBUG_API_DIR.mkdir(exist_ok=True)

HOME_URL = "https://www.tax.gov.kh/kh"
GLOSSARY_URL = "https://www.tax.gov.kh/kh/glossary"

KHMER_REGEX = re.compile(r"[\u1780-\u17FF]")
QUESTION_REGEX = re.compile(
    r"^(តើ|ហេតុអ្វី|ហេតុអី|ពេលណា|នៅពេលណា|ដោយរបៀបណា|របៀប|សំណួរ)"
)


def clean_text(text: str) -> str:
    """Clean spaces and invisible Khmer characters."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_khmer(text: str) -> bool:
    return bool(KHMER_REGEX.search(text or ""))


def open_page(page, url: str):
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    try:
        page.wait_for_load_state("networkidle", timeout=10000)
    except Exception:
        page.wait_for_timeout(3000)


def attach_api_sniffer(page, saved_apis: list):
    """Save any Khmer JSON API responses automatically."""
    def handle_response(response):
        try:
            ctype = response.headers.get("content-type", "")
            if "application/json" not in ctype or response.status != 200:
                return
            data = response.json()
            raw_str = json.dumps(data, ensure_ascii=False)
            if is_khmer(raw_str) and len(raw_str) > 100:
                idx = len(saved_apis) + 1
                out_file = DEBUG_API_DIR / f"api_{idx}.json"
                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {"url": response.url, "data": data},
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
                saved_apis.append((response.url, out_file))
                print(f"  [API FOUND] Saved JSON -> {out_file.name} ({response.url})")
        except Exception:
            pass

    page.on("response", handle_response)


def click_next_page(page) -> bool:
    """Try clicking a pagination 'Next' button. Returns True if moved to next page."""
    next_selectors = [
        "a[rel='next']",
        "button[aria-label*='Next' i]",
        "a[aria-label*='Next' i]",
        "li.page-item:not(.disabled) a:has-text('»')",
        "li.page-item:not(.disabled) a:has-text('›')",
        "li.page-item:not(.disabled) a:has-text('បន្ទាប់')",
        "button:not([disabled]):has-text('បន្ទាប់')",
    ]
    for sel in next_selectors:
        btn = page.locator(sel).first
        if btn.count() > 0 and btn.is_visible():
            try:
                btn.scroll_into_view_if_needed()
                btn.click(timeout=3000)
                page.wait_for_timeout(2000)
                return True
            except Exception:
                continue
    return False


# ---------------- PART 1: SCRAPE FAQ (សំណួរ-ចម្លើយ) ----------------
def find_faq_url(page) -> str | None:
    """Open GDT Khmer homepage and grab the real FAQ link."""
    print(f"Opening homepage: {HOME_URL}")
    open_page(page, HOME_URL)

    link = page.locator("a").filter(has_text=re.compile(r"សំណួរ")).first
    if link.count() > 0:
        href = link.get_attribute("href")
        if href:
            faq_url = urljoin(HOME_URL, href)
            print(f"Found real FAQ URL: {faq_url}")
            return faq_url
    return None


def scrape_faq(page) -> list[dict]:
    records = []
    faq_url = find_faq_url(page)
    if not faq_url:
        print("Could not find FAQ link on homepage.")
        return records

    open_page(page, faq_url)

    for page_num in range(1, 21):  # Safety limit: max 20 pages
        print(f"\nScanning FAQ page {page_num}: {page.url}")
        selector = (
            ".accordion-button, .card-header button, .card-header a, "
            "[data-bs-toggle='collapse'], [data-toggle='collapse'], "
            "summary, [aria-expanded], h3, h4, h5"
        )
        elements = page.locator(selector)
        found_on_page = 0

        for i in range(elements.count()):
            el = elements.nth(i)
            try:
                q = clean_text(el.inner_text(timeout=500))
                if not q or len(q) > 300 or not is_khmer(q):
                    continue
                if not (QUESTION_REGEX.match(q) or q.endswith("?")):
                    continue

                # Click to expand if it's an accordion
                try:
                    el.scroll_into_view_if_needed()
                    el.click(timeout=2000)
                    page.wait_for_timeout(400)
                except Exception:
                    pass

                # Grab parent container text containing Q + A
                combined = el.evaluate("""
                    (node) => {
                        let cur = node;
                        const qLen = (node.innerText || "").length;
                        for (let step = 0; step < 6 && cur; step++) {
                            const txt = cur.innerText || "";
                            if (txt.length > qLen + 15) return txt;
                            cur = cur.parentElement;
                        }
                        return "";
                    }
                """)
                combined = clean_text(combined)
                answer = (
                    clean_text(combined[len(q):])
                    if combined.startswith(q)
                    else ""
                )

                if answer and is_khmer(answer) and not QUESTION_REGEX.match(answer):
                    records.append({
                        "input": q,
                        "output": answer,
                        "category": "GDT FAQ",
                        "source": page.url,
                    })
                    found_on_page += 1
                    print("  FAQ SUCCESS:", q[:65])
            except Exception:
                continue

        print(f"  -> Collected {found_on_page} FAQs on page {page_num}")
        if not click_next_page(page):
            break

    return records


# ---------------- PART 2: SCRAPE GLOSSARY (សទ្ទានុក្រមពន្ធដារ) ----------------
def scrape_glossary(page) -> list[dict]:
    records = []
    print(f"\nOpening Glossary: {GLOSSARY_URL}")
    open_page(page, GLOSSARY_URL)

    seen_terms = set()

    for page_num in range(1, 31):  # Safety limit: max 30 pages
        print(f"Scanning Glossary page {page_num}...")

        # Try clicking each glossary card/item or reading term + definition blocks
        items = page.evaluate("""
            () => {
                const results = [];
                const blocks = document.querySelectorAll(
                    ".card, .glossary-item, .accordion-item, article, li, tr"
                );
                for (const b of blocks) {
                    const txt = (b.innerText || "").trim();
                    if (!txt || txt.length < 25 || txt.length > 3000) continue;
                    // Look for definition marker or heading + paragraph
                    const heading = b.querySelector("h1, h2, h3, h4, h5, strong, .title, td:first-child");
                    if (heading) {
                        const term = (heading.innerText || "").trim();
                        const rest = txt.replace(term, "").trim();
                        if (term.length >= 2 && term.length <= 150 && rest.length >= 15) {
                            results.push({term, definition: rest});
                        }
                    }
                }
                return results;
            }
        """)

        added = 0
        for item in items:
            term = clean_text(item["term"])
            definition = clean_text(item["definition"])

            # Filter for real Khmer definitions
            if (
                term not in seen_terms
                and is_khmer(term)
                and is_khmer(definition)
                and len(definition) > 20
            ):
                seen_terms.add(term)
                question = f"តើ「{term}」មានន័យដូចម្ដេច?"
                records.append({
                    "input": question,
                    "output": definition,
                    "category": "GDT Glossary",
                    "source": page.url,
                })
                added += 1

        print(f"  -> Added {added} glossary terms on page {page_num}")
        if added == 0 or not click_next_page(page):
            break

    return records


# ---------------- SAVE DATASET ----------------
def save_dataset(records: list[dict]):
    unique = []
    seen = set()
    for r in records:
        if r["input"] not in seen:
            seen.add(r["input"])
            unique.append(r)

    if not unique:
        print("\nNo HTML Q&As extracted. Check data/tax_api_debug/ for captured JSON APIs!")
        return

    with open(OUTPUT_DIR / "tax_gov_faq.json", "w", encoding="utf-8") as f:
        json.dump(unique, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_DIR / "tax_gov_faq.jsonl", "w", encoding="utf-8") as f:
        for item in unique:
            json.dump(
                {"input": item["input"], "output": item["output"]},
                f,
                ensure_ascii=False,
            )
            f.write("\n")

    pd.DataFrame(unique).to_csv(
        OUTPUT_DIR / "tax_gov_faq.csv", index=False, encoding="utf-8-sig"
    )

    print(f"\n========== DONE: Saved {len(unique)} records ==========")
    print("Files saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    saved_apis = []
    all_records = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page(
            locale="km-KH",
            viewport={"width": 1440, "height": 1000},
        )
        attach_api_sniffer(page, saved_apis)

        all_records.extend(scrape_faq(page))
        all_records.extend(scrape_glossary(page))

        browser.close()

    save_dataset(all_records)
    if saved_apis:
        print(f"\nCaptured {len(saved_apis)} JSON API files in: {DEBUG_API_DIR.resolve()}")