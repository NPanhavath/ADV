"""
Merge and clean Khmer FAQ datasets in smart-khmer-dataset/data/.

Handles:
1. tax_gov_faq.csv   - Drops 46 Table-of-Contents (TOC) index rows, strips leading
                       Khmer/ASCII numbering prefixes (e.g. "៣. "), fixes soft-hyphen
                       (\xad) and Private-Use-Area Wingdings bullet artifacts,
                       normalizes quotes/whitespace, and deduplicates questions.
2. cellcard_faq.csv  - Strips redundant "ចម្លើយ <repeated question>" prefix from answers.
3. smart_faq.csv     - Gracefully skips if empty (0 rows) and automatically cleans
                       ZWSP (\u200b) & whitespace if populated later.

Outputs:
- data/merged_khmer_faq_cleaned.csv
- data/merged_khmer_faq_cleaned.jsonl
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

SOURCE_FILES = [
    ("tax_gov_faq", DATA_DIR / "tax_gov_faq.csv"),
    ("cellcard_faq", DATA_DIR / "cellcard_faq.csv"),
    ("smart_faq", DATA_DIR / "smart_faq.csv"),
]

# Compiled regex patterns for Khmer FAQ cleaning
LEADING_NUMBER_RE = re.compile(r"^[\s\d០-៩]+[\.\)\-–:]\s*")
TOC_HEADER_RE = re.compile(r"^សំណួរ\s*និងចម្លើយ")
PUA_BULLET_RE = re.compile(r"[\xad\uf02d\uf0fc\uf0a7\uf0d8•▪]")
INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Clean invisible Unicode characters, PDF/Word bullet glyphs, and excess spaces."""
    if not isinstance(text, str):
        return ""
    text = INVISIBLE_CHARS_RE.sub("", text)
    text = text.replace("\u00a0", " ")
    # Replace soft hyphens & Word/PDF PUA bullet icons with clean hyphen bullets
    text = PUA_BULLET_RE.sub(" - ", text)
    # Normalize Japanese corner brackets occasionally found in glossary entries
    text = text.replace("「", "“").replace("」", "”")
    # Collapse repeated spaces and normalize spacing around clean bullets
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def clean_row(input_text: str, output_text: str, source_name: str) -> tuple[str, str, str | None]:
    """
    Clean a single (input, output) Q&A pair.
    Returns (cleaned_input, cleaned_output, drop_reason_or_None).
    """
    q = normalize_text(input_text)
    a = normalize_text(output_text)

    if not q or not a:
        return "", "", "empty_field"

    # 1. Drop Tax GDT Table-of-Contents (TOC) index rows (category header -> list of questions)
    if source_name == "tax_gov_faq" and TOC_HEADER_RE.match(q) and re.match(r"^១\.", a):
        return "", "", "toc_index_row"

    # 2. Strip leading numbering prefix (e.g., "៣. ", "១០. ") from Tax GDT questions
    if source_name == "tax_gov_faq":
        q = LEADING_NUMBER_RE.sub("", q).strip()

    # 3. Strip redundant "ចម្លើយ <repeated question>" echo from Cellcard answers
    if source_name == "cellcard_faq":
        if a.startswith("ចម្លើយ"):
            remainder = a[len("ចម្លើយ"):].lstrip(" :៖")
            if remainder.startswith(q):
                a = remainder[len(q):].strip()
            else:
                # Fallback: strip matching prefix ignoring minor spacing differences
                q_compact = MULTI_SPACE_RE.sub(" ", q)
                if remainder.startswith(q_compact):
                    a = remainder[len(q_compact):].strip()
                else:
                    a = remainder.strip()

    # 4. Final length sanity check
    if len(q) < 5 or len(a) < 10:
        return "", "", "too_short"

    return q, a, None


def load_source_csv(path: Path) -> list[dict]:
    """Safely read a CSV file; returns empty list if missing or 0 rows."""
    if not path.exists() or path.stat().st_size <= 5:
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        return list(reader)


def merge_and_clean() -> pd.DataFrame:
    cleaned_records: list[dict] = []
    seen_questions: set[str] = set()
    audit_rows: list[dict] = []

    for source_name, csv_path in SOURCE_FILES:
        raw_rows = load_source_csv(csv_path)
        stats = Counter()
        stats["raw_rows"] = len(raw_rows)

        for row in raw_rows:
            raw_in = row.get("input", "")
            raw_out = row.get("output", "")
            category = normalize_text(row.get("category", "General")) or "General"

            q, a, drop_reason = clean_row(raw_in, raw_out, source_name)
            if drop_reason:
                stats[f"dropped_{drop_reason}"] += 1
                continue

            # Deduplicate by normalized question text (case-folded)
            dedup_key = q.lower()
            if dedup_key in seen_questions:
                stats["dropped_duplicate"] += 1
                continue

            seen_questions.add(dedup_key)
            stats["kept_rows"] += 1
            cleaned_records.append(
                {
                    "input": q,
                    "output": a,
                    "source_dataset": source_name,
                    "category": category,
                }
            )

        audit_rows.append(
            {
                "source_dataset": source_name,
                "raw_rows": stats["raw_rows"],
                "dropped_toc": stats["dropped_toc_index_row"],
                "dropped_dup": stats["dropped_duplicate"],
                "dropped_other": stats["dropped_empty_field"] + stats["dropped_too_short"],
                "kept_rows": stats["kept_rows"],
            }
        )

    df_clean = pd.DataFrame(cleaned_records)
    audit_df = pd.DataFrame(audit_rows)

    csv_out = DATA_DIR / "merged_khmer_faq_cleaned.csv"
    jsonl_out = DATA_DIR / "merged_khmer_faq_cleaned.jsonl"

    df_clean.to_csv(csv_out, index=False, encoding="utf-8-sig")
    with open(jsonl_out, "w", encoding="utf-8") as f:
        for rec in cleaned_records:
            f.write(
                json.dumps(
                    {
                        "input": rec["input"],
                        "output": rec["output"],
                        "source_dataset": rec["source_dataset"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print("=== DATASET CLEANING & MERGE AUDIT ===")
    print(audit_df.to_string(index=False))
    print(f"\nTotal merged clean rows: {len(df_clean)}")
    print(f"Saved CSV  : {csv_out}")
    print(f"Saved JSONL: {jsonl_out}")

    # Quick post-clean quality verification
    assert df_clean["input"].isna().sum() == 0, "Found NaN inputs!"
    assert df_clean["output"].isna().sum() == 0, "Found NaN outputs!"
    assert df_clean["input"].duplicated().sum() == 0, "Found duplicate inputs!"
    assert not df_clean["input"].str.match(TOC_HEADER_RE).any(), "TOC row leaked!"
    assert not df_clean["output"].str.startswith("ចម្លើយ ").any(), "Cellcard echo leaked!"
    assert not df_clean["output"].str.contains(r"[\xad\uf02d\uf0fc\uf0a7\uf0d8\u200b]", regex=True).any(), (
        "Special artifact character leaked!"
    )
    print("\nAll post-clean assertions PASSED!")

    print("\n--- Sample Cleaned Rows ---")
    for src in df_clean["source_dataset"].unique():
        sample = df_clean[df_clean["source_dataset"] == src].iloc[0]
        print(f"[{src}]")
        print(f"  IN : {sample['input']}")
        print(f"  OUT: {sample['output'][:180]}...")

    return df_clean


if __name__ == "__main__":
    merge_and_clean()
