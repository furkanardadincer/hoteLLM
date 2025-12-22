# -*- coding: utf-8 -*-
"""
07_build_sft_jsonl.py
Build SFT train/val JSONL from prepared data + KB, using gold_doc_ids to build RAG context.

Expected prepared-dir artifacts (auto-detected):
- hotel_kb_v2.jsonl OR hotel_kb.jsonl
- hotel_training_data_with_gold_v2.json OR hotel_training_data_with_gold.json

Outputs:
- prepared/sft/sft_train.jsonl
- prepared/sft/sft_val.jsonl
- prepared/sft/human_eval_template.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# -------------------------
# Helpers
# -------------------------

def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    return rows

def safe_str(x: Any) -> str:
    return "" if x is None else str(x)

def normalize_space(s: str) -> str:
    s = safe_str(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def detect_prepared_files(prepared_dir: Path) -> Tuple[Path, Path]:
    # Prefer v2 KB if present
    kb_v2 = prepared_dir / "hotel_kb_v2.jsonl"
    kb_v1 = prepared_dir / "hotel_kb.jsonl"
    if kb_v2.exists():
        kb_path = kb_v2
    elif kb_v1.exists():
        kb_path = kb_v1
    else:
        raise FileNotFoundError(f"KB bulunamadı: {kb_v2} veya {kb_v1}")

    # Prefer v2 train+gold if present
    tg_v2 = prepared_dir / "hotel_training_data_with_gold_v2.json"
    tg_v1 = prepared_dir / "hotel_training_data_with_gold.json"
    if tg_v2.exists():
        train_path = tg_v2
    elif tg_v1.exists():
        train_path = tg_v1
    else:
        raise FileNotFoundError(f"Train+gold bulunamadı: {tg_v2} veya {tg_v1}")

    return kb_path, train_path

def guess_doc_id(doc: Dict[str, Any]) -> Optional[str]:
    # Common keys
    for k in ["doc_id", "location_id", "id", "hotel_id"]:
        v = doc.get(k)
        if v is not None and safe_str(v).strip():
            return safe_str(v).strip()
    return None

def guess_doc_text(doc: Dict[str, Any]) -> str:
    # Prefer already prepared text
    for k in ["text", "content", "kb_text", "document", "ctx", "context"]:
        v = doc.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()

    # Fallback: build minimal text from structured fields if present
    name = safe_str(doc.get("name") or doc.get("hotel_name")).strip()
    city = safe_str(doc.get("city")).strip()
    rating = doc.get("rating")
    review_count = doc.get("review_count")
    address = ""
    addr = doc.get("address")
    if isinstance(addr, dict):
        address = safe_str(addr.get("address_string") or "").strip()
    elif isinstance(addr, str):
        address = addr.strip()
    amenities = doc.get("amenities")
    if isinstance(amenities, list):
        amenities_s = ", ".join([safe_str(x).strip() for x in amenities[:25] if safe_str(x).strip()])
    else:
        amenities_s = safe_str(amenities).strip()

    parts = []
    if name:
        parts.append(f"Otel Adı: {name}")
    if city:
        parts.append(f"Şehir: {city}")
    if rating is not None:
        rc = f" ({review_count} değerlendirme)" if review_count is not None else ""
        parts.append(f"Puan: {rating}/5.0{rc}")
    if address:
        parts.append(f"Adres: {address}")
    if amenities_s:
        parts.append(f"Olanaklar: {amenities_s}")
    return "\n".join(parts).strip()

def extract_gold_ids(ex: Dict[str, Any]) -> List[str]:
    # multiple possible keys
    for k in ["gold_doc_ids", "gold_docs", "gold", "doc_ids", "retrieval_gold"]:
        v = ex.get(k)
        if isinstance(v, list):
            out = [safe_str(x).strip() for x in v if safe_str(x).strip()]
            if out:
                return out
        if isinstance(v, (str, int)) and safe_str(v).strip():
            return [safe_str(v).strip()]
    return []

def llama3_text(system: str, user: str, assistant: str) -> str:
    # Llama 3.x style chat format (works fine as plain text for SFT)
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{system}\n"
        "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"{user}\n"
        "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        f"{assistant}\n"
        "<|eot_id|>"
    )

DEFAULT_SYSTEM = (
    "Sen Türkçe cevap veren bir otel asistanısın.\n"
    "- Cevaplarını yalnızca 'Otel Bilgileri' kısmındaki verilere dayanarak ver.\n"
    "- Bilgi bağlamda yoksa aynen şunu yaz: 'Bu bilgi veride mevcut değil.'\n"
    "- Yeni otel adı/telefon/e-posta/web sitesi UYDURMA.\n"
    "- Kullanıcı selamlaşırsa kısa ve kibar cevap ver, sonra otel sorusu iste."
)

def build_user_prompt(context: str, question: str) -> str:
    context = context.strip()
    question = question.strip()
    if context:
        return (
            "Otel Bilgileri:\n"
            f"{context}\n\n"
            f"Soru: {question}\n\n"
            "Cevap:"
        )
    # for chitchat / no-context examples
    return f"Soru: {question}\n\nCevap:"


@dataclass
class BuildStats:
    total: int = 0
    built_ctx: int = 0
    empty_ctx_fallback: int = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True, help=".../prepared")
    ap.add_argument("--kb-path", default="", help="Optional override KB jsonl path")
    ap.add_argument("--train-path", default="", help="Optional override train+gold json path")
    ap.add_argument("--out-subdir", default="sft", help="Output subdir under prepared-dir")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-docs", type=int, default=3)
    ap.add_argument("--max-chars-per-doc", type=int, default=1800)
    ap.add_argument("--max-context-chars", type=int, default=3500)
    ap.add_argument("--human-eval-rows", type=int, default=50)
    args = ap.parse_args()

    prepared_dir = Path(args.prepared_dir)
    if not prepared_dir.exists():
        raise FileNotFoundError(f"prepared-dir yok: {prepared_dir}")

    if args.kb_path and args.train_path:
        kb_path = Path(args.kb_path)
        train_path = Path(args.train_path)
    else:
        kb_path, train_path = detect_prepared_files(prepared_dir)
        if args.kb_path:
            kb_path = Path(args.kb_path)
        if args.train_path:
            train_path = Path(args.train_path)

    if not kb_path.exists():
        raise FileNotFoundError(f"KB yok: {kb_path}")
    if not train_path.exists():
        raise FileNotFoundError(f"Train+gold yok: {train_path}")

    # Load KB docs
    kb_docs = read_jsonl(kb_path)
    doc_map: Dict[str, str] = {}
    for d in kb_docs:
        did = guess_doc_id(d)
        if not did:
            continue
        doc_map[did] = guess_doc_text(d)

    # Load training data
    train_data = read_json(train_path)
    if not isinstance(train_data, list):
        raise ValueError("Train+gold JSON list olmalı.")

    stats = BuildStats(total=len(train_data))

    # Build SFT rows
    sft_rows: List[Dict[str, Any]] = []
    for ex in train_data:
        if not isinstance(ex, dict):
            continue

        instruction = normalize_space(ex.get("instruction", ""))
        output = safe_str(ex.get("output", "")).strip()
        if not instruction or not output:
            # skip broken rows
            continue

        gold_ids = extract_gold_ids(ex)

        # Build context from gold docs (if any)
        ctx_parts: List[str] = []
        if gold_ids:
            for did in gold_ids[: args.max_docs]:
                t = doc_map.get(safe_str(did).strip(), "").strip()
                if not t:
                    continue
                if len(t) > args.max_chars_per_doc:
                    t = t[: args.max_chars_per_doc].rstrip() + "..."
                ctx_parts.append(t)

        context = "\n\n---\n\n".join([p for p in ctx_parts if p]).strip()
        if context:
            stats.built_ctx += 1
            if len(context) > args.max_context_chars:
                context = context[: args.max_context_chars].rstrip() + "..."
        else:
            # fallback to existing context if present, else empty
            context = safe_str(ex.get("context", "")).strip()
            if not context:
                stats.empty_ctx_fallback += 1

        user_prompt = build_user_prompt(context, instruction)

        row = {
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": output},
            ],
            "text": llama3_text(DEFAULT_SYSTEM, user_prompt, output),
            "meta": {
                "gold_doc_ids": gold_ids,
                "has_context": bool(context.strip()),
            }
        }
        sft_rows.append(row)

    # Split train/val
    rnd = random.Random(args.seed)
    idxs = list(range(len(sft_rows)))
    rnd.shuffle(idxs)
    val_n = max(1, int(round(len(idxs) * args.val_ratio)))
    val_ids = set(idxs[:val_n])

    train_out = []
    val_out = []
    for i, row in enumerate(sft_rows):
        if i in val_ids:
            val_out.append(row)
        else:
            train_out.append(row)

    out_dir = prepared_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path_out = out_dir / "sft_train.jsonl"
    val_path_out = out_dir / "sft_val.jsonl"
    human_csv_out = out_dir / "human_eval_template.csv"

    # Write JSONL
    with train_path_out.open("w", encoding="utf-8") as f:
        for r in train_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with val_path_out.open("w", encoding="utf-8") as f:
        for r in val_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Human eval CSV (sample from val)
    sample_n = min(args.human_eval_rows, len(val_out))
    sample = val_out[:]
    rnd.shuffle(sample)
    sample = sample[:sample_n]

    with human_csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "gold_doc_ids", "model_answer", "human_notes"])
        for j, r in enumerate(sample, 1):
            user_msg = r["messages"][1]["content"]
            # extract question line (best-effort)
            q = user_msg
            m = re.search(r"Soru:\s*(.+?)\n", user_msg)
            if m:
                q = m.group(1).strip()
            gold = ",".join(r.get("meta", {}).get("gold_doc_ids", []))
            w.writerow([j, q, gold, "", ""])

    # Print summary
    print(f"[OK] train: {train_path_out} (n={len(train_out)})")
    print(f"[OK] val:   {val_path_out} (n={len(val_out)})")
    print(f"[OK] human: {human_csv_out} (rows={sample_n})")
    if stats.empty_ctx_fallback:
        print(f"[WARN] context could not be built for {stats.empty_ctx_fallback} examples (empty ctx fallback).")
    print(f"[STATS] total_in={stats.total} usable={len(sft_rows)} built_ctx={stats.built_ctx} empty_ctx={stats.empty_ctx_fallback}")
    print(f"[INFO] KB={kb_path.name} docs={len(doc_map)}  TrainGold={train_path.name}")

if __name__ == "__main__":
    main()
