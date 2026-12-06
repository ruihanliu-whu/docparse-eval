"""Reproduce all four-group evaluation metrics, paired comparisons, and Top-K
long-tail fallback diagnostics from the anonymized per-page score table.

Usage:
    python scripts/reproduce_analysis.py
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PER_PAGE_CSV = ROOT / "data" / "docparse_four_group_per_page.csv"

MODEL_LABELS = {
    "base": "Qwen3.5-4B Base",
    "lora_epoch1": "Qwen3.5-4B LoRA (1 ep)",
    "qwen25_contest": "Qwen2.5-VL-3B Contest LoRA",
    "paddleocr_vl16": "PaddleOCR-VL-1.6",
}


def load_per_page(path: Path) -> dict[str, dict[str, dict]]:
    by_model: dict[str, dict[str, dict]] = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            img = row["image"]
            by_model[model][img] = {
                "ref_chars": int(row["reference_chars"]),
                "edits": int(row["text_edits"]),
                "ref_tables": int(row["reference_tables"]),
                "pred_tables": int(row["predicted_tables"]),
                "table_exact": int(row["table_structure_exact"]),
                "hit_limit": None
                if row["hit_generation_limit"] == ""
                else int(row["hit_generation_limit"]),
            }
    return by_model


def main() -> None:
    by_model = load_per_page(PER_PAGE_CSV)
    base_rows = by_model["base"]
    total_ref_chars = sum(r["ref_chars"] for r in base_rows.values())
    assert len(base_rows) == 400, f"Expected 400 pages, got {len(base_rows)}"

    print("=" * 90)
    print(f"1. Four-Group Summary (400 paired pages, {total_ref_chars:,} reference body chars)")
    print("=" * 90)
    print(
        f"{'Model':<28} {'CER (%)':>9} {'Edits':>9} "
        f"{'Table Exact':>13} {'Table Det':>10} {'No-Tab FP':>10} {'Limit':>6}"
    )
    for key in ["base", "lora_epoch1", "qwen25_contest", "paddleocr_vl16"]:
        rows = by_model[key]
        edits = sum(r["edits"] for r in rows.values())
        cer = 100.0 * edits / total_ref_chars
        t_pages = [r for r in rows.values() if r["ref_tables"] > 0]
        nt_pages = [r for r in rows.values() if r["ref_tables"] == 0]
        t_exact = sum(r["table_exact"] for r in t_pages)
        t_det = sum(1 for r in t_pages if r["pred_tables"] > 0)
        nt_fp = sum(1 for r in nt_pages if r["pred_tables"] > 0)
        limits = [r["hit_limit"] for r in rows.values() if r["hit_limit"] is not None]
        limit_str = str(sum(limits)) if limits else "N/A"
        print(
            f"{MODEL_LABELS[key]:<28} {cer:>8.3f}% {edits:>9,} "
            f"{t_exact:>2}/{len(t_pages)} ({100*t_exact/len(t_pages):>5.1f}%) "
            f"{t_det:>4}/{len(t_pages):<4} {nt_fp:>4}/{len(nt_pages):<4} {limit_str:>6}"
        )

    print("\n" + "=" * 78)
    print("2. Paired Page-Level Comparison vs. Qwen3.5-4B Base")
    print("=" * 78)
    print(f"{'Model':<28} {'Better':>7} {'Tie':>6} {'Worse':>7} {'Median dE':>10} {'Net dE':>13}")
    for key in ["lora_epoch1", "qwen25_contest", "paddleocr_vl16"]:
        rows = by_model[key]
        deltas = [rows[img]["edits"] - base_rows[img]["edits"] for img in base_rows]
        better = sum(1 for d in deltas if d < 0)
        tie = sum(1 for d in deltas if d == 0)
        worse = sum(1 for d in deltas if d > 0)
        med = statistics.median(deltas)
        net = sum(deltas)
        print(f"{MODEL_LABELS[key]:<28} {better:>7} {tie:>6} {worse:>7} {med:>10.1f} {net:>+13,}")

    print("\n" + "=" * 78)
    print("3. Long-Tail Diagnosis: Qwen3.5-4B LoRA Top-5 Worst Regressions vs. Base")
    print("=" * 78)
    lora_rows = by_model["lora_epoch1"]
    ranked = sorted(
        ((img, lora_rows[img]["edits"] - base_rows[img]["edits"]) for img in base_rows),
        key=lambda x: x[1],
        reverse=True,
    )
    net_delta = sum(d for _, d in ranked)
    for idx, (img, delta) in enumerate(ranked[:5], 1):
        share = 100.0 * delta / net_delta
        print(
            f"  #{idx}  {img}  Base={base_rows[img]['edits']:,}  "
            f"LoRA={lora_rows[img]['edits']:,}  dE={delta:+,} ({share:.2f}% of net dE)"
        )

    print("\n" + "=" * 78)
    print("4. Top-K Fallback Sensitivity (Replacing Top-K Worst LoRA Pages with Base)")
    print("=" * 78)
    lora_total = sum(r["edits"] for r in lora_rows.values())
    for k in [0, 1, 2, 3, 5, 10, 20]:
        saved = sum(d for _, d in ranked[:k])
        cer_k = 100.0 * (lora_total - saved) / total_ref_chars
        print(f"  K={k:<2}  ->  Diagnostic Body CER = {cer_k:.3f}%")


if __name__ == "__main__":
    main()
