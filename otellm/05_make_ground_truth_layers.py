#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True, type=str)
    ap.add_argument("--in-file", default="hotel_training_data_with_gold_v2.json", type=str)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    prepared = Path(args.prepared_dir)
    in_path = prepared / args.in_file
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    data = load_json(in_path)

    full_rows = []
    qa_rows = []
    retr_rows = []

    for i, ex in enumerate(data):
        q = ex.get("instruction", "").strip()
        ref = ex.get("output", "").strip()

        gold = (
            ex.get("gold_doc_ids")
            or ex.get("gold_docs")
            or ex.get("gold_doc_id")
            or []
        )
        if isinstance(gold, str):
            gold = [gold]
        gold = [str(x) for x in gold if str(x).strip()]

        row_full = {
            "qid": i,
            "question": q,
            "reference_answer": ref,
            "gold_doc_ids": gold,
        }
        full_rows.append(row_full)

        qa_rows.append({
            "qid": i,
            "question": q,
            "reference_answer": ref,
        })

        # Retriever metriklerini (Recall@k, Precision@k, MRR, nDCG) düzgün hesaplamak için
        # sadece gold_doc_ids olanları retrieval GT’ye dahil etmek daha sağlıklı.
        if gold:
            retr_rows.append({
                "qid": i,
                "question": q,
                "gold_doc_ids": gold,
            })

    out_full = prepared / "ground_truth_full_v2.jsonl"
    out_qa   = prepared / "ground_truth_qa_v2.jsonl"
    out_ret  = prepared / "ground_truth_retrieval_v2.jsonl"

    write_jsonl(out_full, full_rows)
    write_jsonl(out_qa, qa_rows)
    write_jsonl(out_ret, retr_rows)

    print(f"[OK] full:      {out_full}  (n={len(full_rows)})")
    print(f"[OK] qa:        {out_qa}    (n={len(qa_rows)})")
    print(f"[OK] retrieval: {out_ret}   (n={len(retr_rows)})")

if __name__ == "__main__":
    main()
