import csv
from pathlib import Path
import fitz

print("=== Physical Corpus Audit ===")
pdf_pages_total = 0
pdf_text_pages_total = 0
with open("data/sources.csv", "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for r in reader:
        sid = r.get("source_id")
        fp = r.get("file_path")
        p = Path(fp)
        if not p.exists():
            print(f"MISSING ON DISK: {sid:25s} -> {fp}")
        elif fp.endswith(".pdf"):
            doc = fitz.open(p)
            pages = len(doc)
            text_pages = sum(1 for page in doc if len(page.get_text().strip()) > 0)
            chars = sum(len(page.get_text()) for page in doc)
            pdf_pages_total += pages
            pdf_text_pages_total += text_pages
            print(f"PDF  : {sid:25s} | physical_pages={pages:3d} | text_bearing_pages={text_pages:3d} | chars={chars:7d} | {fp}")
        else:
            print(f"HTML : {sid:25s} | size_bytes={p.stat().st_size:7d} | {fp}")

print(f"\nTotal physical PDF pages: {pdf_pages_total}")
print(f"Total text-bearing PDF pages: {pdf_text_pages_total}")
