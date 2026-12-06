import csv
import json
import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup
from rapidfuzz.distance import Levenshtein

ROOT = Path("/workspace")
PRED = ROOT / "runs/qwen35-4b-docparse/holdout_predictions"


def load_jsonl(path):
    rows = {}
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            image = row["image"]
            if image in rows:
                raise ValueError(f"{path}:{line_no}: 重复样本 {image}")
            rows[image] = row
    return rows


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", "", text)


def parse_document(html):
    html = re.sub(
        r"\A\s*```(?:html)?[ \t]*\r?\n|\r?\n```[ \t]*\s*\Z",
        "", html, flags=re.IGNORECASE,
    )
    doc = BeautifulSoup(html, "html.parser")
    for tag in doc.find_all(["script", "style", "head"]):
        tag.decompose()

    # 表格结构按页比较，保留表格顺序、行、单元格类型及跨行跨列。
    tables = []
    for table in doc.find_all("table"):
        rows = []
        for row in table.find_all("tr"):
            if row.find_parent("table") is not table:
                continue
            rows.append(tuple(
                (cell.name, cell.get("rowspan", "1"), cell.get("colspan", "1"))
                for cell in row.find_all(["td", "th"], recursive=False)
            ))
        tables.append(tuple(rows))

    for table in reversed(doc.find_all("table")):
        table.decompose()
    return normalize(doc.get_text()), tuple(tables)


def write_csv(name, rows):
    path = PRED / name
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


reference = load_jsonl(ROOT / "qwen35-holdout.jsonl")
if len(reference) != 400:
    raise ValueError(f"正式评测清单应有 400 条，实际 {len(reference)} 条")

groups = {}
for name, path in {
    "base": PRED / "base.jsonl",
    "lora_epoch1": PRED / "lora_epoch1.jsonl",
    "qwen25_contest": ROOT / "runs/qwen25-contest/qwen25_holdout.jsonl",
    "paddleocr_vl16": ROOT / "runs/paddleocr-vl16/holdout/predictions.jsonl",
}.items():
    rows = load_jsonl(path)
    if rows.keys() != reference.keys():
        raise ValueError(f"{name}: 样本 ID 与正式评测清单不一致")
    for image, row in rows.items():
        if row["reference"] != reference[image]["suffix"]:
            raise ValueError(f"{name}: 参考标注不一致，样本 {image}")
    groups[name] = rows

gold = {
    image: parse_document(row["suffix"])
    for image, row in reference.items()
}
details = []
summary = []

for name, rows in groups.items():
    for image, row in rows.items():
        ref_text, ref_tables = gold[image]
        pred_text, pred_tables = parse_document(row["prediction"])
        details.append({
            "model": name,
            "image": image,
            "reference_chars": len(ref_text),
            "text_edits": Levenshtein.distance(ref_text, pred_text),
            "reference_tables": len(ref_tables),
            "predicted_tables": len(pred_tables),
            "table_structure_exact": int(ref_tables == pred_tables),
            "hit_generation_limit": None if row["hit_generation_limit"] is None else int(row["hit_generation_limit"]),
        })

    pages = [page for page in details if page["model"] == name]
    table_pages = [page for page in pages if page["reference_tables"]]
    ref_chars = sum(page["reference_chars"] for page in pages)
    edits = sum(page["text_edits"] for page in pages)
    summary.append({
        "model": name,
        "pages": len(pages),
        "text_cer_pct": round(100 * edits / ref_chars, 3) if ref_chars else "",
        "reference_table_pages": len(table_pages),
        "table_structure_exact_pct": round(
            100 * sum(page["table_structure_exact"] for page in table_pages)
            / len(table_pages), 3
        ) if table_pages else "",
        "false_table_pages": sum(
            not page["reference_tables"] and bool(page["predicted_tables"])
            for page in pages
        ),
        "generation_limit_pages": sum(page["hit_generation_limit"] for page in pages) if all(page["hit_generation_limit"] is not None for page in pages) else "",
    })

print("汇总表:", write_csv("docparse_four_group_summary.csv", summary))
print("逐页明细:", write_csv("docparse_four_group_per_page.csv", details))
for row in summary:
    print(json.dumps(row, ensure_ascii=False))
