# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import random

MISSING_ANSWER_CANON = "Bu bilgi veride mevcut değil."

SYSTEM_PROMPT = """Sen bir otel asistanısın.
- Cevaplarını SADECE verilen Bağlam (KB) içeriğine dayandır.
- Bağlamda olmayan bir bilgi sorulursa TAM OLARAK şu cümleyi yaz: "Bu bilgi veride mevcut değil."
- Yeni otel ismi/telefon/web sitesi/e-posta uydurma.
- Kısa ve net cevap ver.
"""

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out

def normalize_missing(ans: str) -> str:
    a = (ans or "").strip()
    # Sende bazen "Bu bilgi mevcut değil." geçiyor → kanonik hale getir
    if a.lower() in {"bu bilgi mevcut değil.", "bu bilgi mevcut degil.", "bu bilgi mevcut değil"}:
        return MISSING_ANSWER_CANON
    if a.lower() in {"bu bilgi veride mevcut değil.", "bu bilgi veride mevcut degil."}:
        return MISSING_ANSWER_CANON
    return a

def build_kb_map(kb_jsonl: Path) -> Dict[int, Dict[str, Any]]:
    kb = {}
    for obj in load_jsonl(kb_jsonl):
        # beklenen: {"doc_id": 12, "text": "...", ...}
        did = obj.get("doc_id")
        if did is None:
            continue
        try:
            did = int(did)
        except Exception:
            continue
        kb[did] = obj
    if not kb:
        raise ValueError(f"KB boş/okunamadı: {kb_jsonl}")
    return kb

def get_gold_ids(ex: Dict[str, Any]) -> List[int]:
    # farklı isim ihtimallerine tolerans
    if "gold_doc_ids" in ex and isinstance(ex["gold_doc_ids"], list):
        return [int(x) for x in ex["gold_doc_ids"] if str(x).isdigit()]
    if "gold_doc_id" in ex:
        try:
            return [int(ex["gold_doc_id"])]
        except Exception:
            return []
    if "doc_id" in ex:
        try:
            return [int(ex["doc_id"])]
        except Exception:
            return []
    return []

def build_context_from_gold(kb: Dict[int, Dict[str, Any]], gold_ids: List[int], max_chars: int = 6000) -> str:
    parts = []
    for did in gold_ids:
        doc = kb.get(did)
        if not doc:
            continue
        title = doc.get("title") or doc.get("hotel_name") or doc.get("name") or f"doc_{did}"
        text = doc.get("text") or doc.get("content") or ""
        block = f"[DOC {did}] {title}\n{text}".strip()
        if block:
            parts.append(block)
    ctx = "\n\n---\n\n".join(parts).strip()
    if len(ctx) > max_chars:
        ctx = ctx[:max_chars].rstrip() + "..."
    return ctx

def to_chatml_example(question: str, context: str, answer: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    user = f"Soru: {question}\n\nBağlam:\n{context}\n\nCevap:"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "meta": meta,
    }

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def write_human_eval_template(path: Path, sample_rows: List[Tuple[str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "question",
        "reference_answer",
        "model_answer",
        "accuracy_1_5",
        "consistency_1_5",
        "completeness_1_5",
        "style_1_5",
        "overall_1_5",
        "notes"
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for q, ref, model in sample_rows:
            w.writerow([q, ref, model, "", "", "", "", "", ""])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--train-gold", default="hotel_training_data_with_gold_v2.json")
    ap.add_argument("--kb", default="hotel_kb.jsonl")
    ap.add_argument("--out-dir", default="sft")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prepared = Path(args.prepared_dir)
    train_path = prepared / args.train_gold
    kb_path = prepared / args.kb

    train = load_json(train_path)
    if not isinstance(train, list):
        raise ValueError("train json list değil")

    kb = build_kb_map(kb_path)

    examples = []
    missing_ctx = 0

    for i, ex in enumerate(train):
        q = (ex.get("instruction") or ex.get("question") or "").strip()
        a = normalize_missing(ex.get("output") or ex.get("answer") or "")
        gold_ids = get_gold_ids(ex)

        ctx = build_context_from_gold(kb, gold_ids)
        if not ctx:
            # fallback: eski 'context' alanın varsa onu kullan (hiç boş bırakma)
            ctx = (ex.get("context") or "").strip()
        if not ctx:
            missing_ctx += 1
            ctx = ""  # en son çare

        meta = {"idx": i, "gold_doc_ids": gold_ids}
        examples.append(to_chatml_example(q, ctx, a, meta))

    random.seed(args.seed)
    random.shuffle(examples)

    n = len(examples)
    n_val = max(1, int(n * args.val_ratio))
    val = examples[:n_val]
    tr = examples[n_val:]

    out_dir = prepared / args.out_dir
    write_jsonl(out_dir / "sft_train.jsonl", tr)
    write_jsonl(out_dir / "sft_val.jsonl", val)

    # Human eval template: val setinden 50 örnek seç
    sample = []
    for ex in val[:50]:
        q = ex["messages"][1]["content"].split("\n\nBağlam:\n", 1)[0].replace("Soru: ", "").strip()
        ref = ex["messages"][2]["content"].strip()
        sample.append((q, ref, ""))

    write_human_eval_template(out_dir / "human_eval_template.csv", sample)

    print(f"[OK] train: {out_dir/'sft_train.jsonl'} (n={len(tr)})")
    print(f"[OK] val:   {out_dir/'sft_val.jsonl'} (n={len(val)})")
    print(f"[OK] human: {out_dir/'human_eval_template.csv'} (rows={len(sample)})")
    if missing_ctx:
        print(f"[WARN] context could not be built for {missing_ctx} examples (empty ctx fallback).")

if __name__ == "__main__":
    main()
