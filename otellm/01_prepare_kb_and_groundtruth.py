# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# === PATHS (WSL) ===
HOTELS_JSON_DIR = r"/mnt/c/Users/user/dev/hoteLLM/tripadvisor_hotels/detailed_hotels"
TRAINING_DATA_PATH = r"/mnt/c/Users/user/dev/hoteLLM/hotel_training_data.json"
OUT_DIR = r"/mnt/c/Users/user/dev/hoteLLM/prepared"

# ----------------------------
# Normalization
# ----------------------------
_TURKISH_CHAR_MAP = str.maketrans({
    "ı": "i", "İ": "i",
    "ş": "s", "Ş": "s",
    "ğ": "g", "Ğ": "g",
    "ü": "u", "Ü": "u",
    "ö": "o", "Ö": "o",
    "ç": "c", "Ç": "c",
})

def normalize_text(s: str) -> str:
    s = (s or "").strip().translate(_TURKISH_CHAR_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ----------------------------
# Robust JSON loader (json / jsonl / list / dict)
# ----------------------------
def _load_json_any(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    # json (list/dict)
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            # sometimes {"hotels":[...]}
            if isinstance(obj.get("hotels"), list):
                return [x for x in obj["hotels"] if isinstance(x, dict)]
            return [obj]
    except Exception:
        pass

    # jsonl
    out: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
            if isinstance(o, dict):
                out.append(o)
        except Exception:
            continue
    return out

# ----------------------------
# Build KB "document text"
# ----------------------------
def safe_get(d: Dict[str, Any], *keys: str, default: Any = "") -> Any:
    cur: Any = d
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur

def build_kb_text(h: Dict[str, Any]) -> str:
    name = h.get("name") or ""
    lid = h.get("location_id") or ""
    city = safe_get(h, "address", "city", default=h.get("city") or "")
    country = safe_get(h, "address", "country", default=h.get("country") or "")
    addr = safe_get(h, "address", "address_string", default=h.get("address_string") or "")
    rating = h.get("rating")
    review_count = h.get("review_count")
    ranking = safe_get(h, "ranking", "ranking_string", default="")
    phone = h.get("phone") or ""
    url = h.get("url") or ""
    amenities = h.get("amenities") if isinstance(h.get("amenities"), list) else []
    amenities = [str(a) for a in amenities][:60]

    # çok uzun review basma; retriever için 1-3 örnek yeter
    reviews = h.get("reviews") if isinstance(h.get("reviews"), list) else []
    sample_reviews = []
    for r in reviews[:3]:
        t = (r.get("text") or "").strip()
        t = re.sub(r"\s+", " ", t)
        if t:
            sample_reviews.append(t[:300])

    parts = [
        f"Otel Adı: {name}",
        f"location_id: {lid}",
        f"Şehir: {city}, {country}".strip(", "),
        f"Adres: {addr}" if addr else "",
        f"Puan: {rating} ({review_count} değerlendirme)" if rating is not None else "",
        f"Sıralama: {ranking}" if ranking else "",
        f"Telefon: {phone}" if phone else "",
        f"URL: {url}" if url else "",
        f"Olanaklar: {', '.join(amenities)}" if amenities else "",
        f"Yorum Örnekleri: {' | '.join(sample_reviews)}" if sample_reviews else "",
    ]
    return "\n".join([p for p in parts if p])

# ----------------------------
# Extract hotel name from training_data context
# ----------------------------
def extract_name_from_context(ctx: str) -> Optional[str]:
    if not ctx:
        return None
    m = re.search(r"^\s*Otel Adı:\s*(.+?)\s*$", ctx, flags=re.MULTILINE)
    if m:
        return m.group(1).strip()
    return None

def extract_city_from_context(ctx: str) -> Optional[str]:
    if not ctx:
        return None
    m = re.search(r"^\s*Şehir:\s*(.+?)\s*$", ctx, flags=re.MULTILINE)
    if m:
        # "Belek, Turkiye" -> "Belek"
        city = m.group(1).split(",")[0].strip()
        return city or None
    return None

def extract_url_from_context(ctx: str) -> Optional[str]:
    if not ctx:
        return None
    m = re.search(r"^\s*URL:\s*(https?://\S+)\s*$", ctx, flags=re.MULTILINE)
    return m.group(1).strip() if m else None

# ----------------------------
# Name -> doc_id index
# ----------------------------
def build_name_index(hotels: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    mp: Dict[str, List[str]] = {}
    for h in hotels:
        lid = str(h.get("location_id") or "").strip()
        nm = str(h.get("name") or "").strip()
        if not lid or not nm:
            continue
        key = normalize_text(nm)
        mp.setdefault(key, [])
        if lid not in mp[key]:
            mp[key].append(lid)
    return mp

def resolve_doc_id(
    hotel_name: str,
    name_index: Dict[str, List[str]],
    url: Optional[str] = None
) -> Optional[List[str]]:
    # 1) exact normalized name
    k = normalize_text(hotel_name)
    if k in name_index:
        return name_index[k]

    # 2) fallback: try cleaning common suffixes
    k2 = re.sub(r"\b(hotel|otel|resort|spa|suites|suite|apart|club|beach)\b", "", k).strip()
    if k2 and k2 in name_index:
        return name_index[k2]

    # 3) last fallback: try partial contains match (best-effort)
    for nk, lids in name_index.items():
        if k and (k in nk or nk in k):
            return lids

    # URL üzerinden location_id çekilebilir (Tripadvisor URL'lerinde -d295121- gibi)
    if url:
        m = re.search(r"-d(\d+)-", url)
        if m:
            return [m.group(1)]

    return None

# ----------------------------
# Main
# ----------------------------
def main():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load hotels (KB source)
    hotels: List[Dict[str, Any]] = []
    for fp in sorted(Path(HOTELS_JSON_DIR).glob("*.json")):
        hotels.extend(_load_json_any(str(fp)))

    # de-dup by location_id
    seen = set()
    uniq_hotels = []
    for h in hotels:
        lid = str(h.get("location_id") or "").strip()
        if not lid or lid in seen:
            continue
        seen.add(lid)
        uniq_hotels.append(h)
    hotels = uniq_hotels

    # 2) Write KB docs (jsonl)
    kb_path = out_dir / "hotel_kb.jsonl"
    with kb_path.open("w", encoding="utf-8") as f:
        for h in hotels:
            doc = {
                "doc_id": str(h.get("location_id")),
                "title": h.get("name"),
                "city": safe_get(h, "address", "city", default=h.get("city") or ""),
                "url": h.get("url"),
                "text": build_kb_text(h),
                "metadata": {
                    "country": safe_get(h, "address", "country", default=h.get("country") or ""),
                    "rating": h.get("rating"),
                    "review_count": h.get("review_count"),
                }
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 3) Name->doc_id map
    name_index = build_name_index(hotels)
    (out_dir / "hotel_name_to_doc_ids.json").write_text(
        json.dumps(name_index, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # 4) Enrich training_data with gold_doc_ids + build ground_truth_eval.jsonl
    train = json.load(open(TRAINING_DATA_PATH, "r", encoding="utf-8"))
    enriched = []
    gt_path = out_dir / "ground_truth_eval.jsonl"

    kept, missing = 0, 0
    with gt_path.open("w", encoding="utf-8") as gtf:
        for ex in train:
            ctx = ex.get("context") or ""
            name = extract_name_from_context(ctx)
            url = extract_url_from_context(ctx)

            gold_doc_ids = None
            if name:
                gold_doc_ids = resolve_doc_id(name, name_index, url=url)

            ex2 = dict(ex)
            ex2.setdefault("meta", {})
            if gold_doc_ids:
                ex2["meta"]["gold_doc_ids"] = gold_doc_ids
                kept += 1

                # ground truth line (Layer-1 + Layer-2)
                gtf.write(json.dumps({
                    "question": ex.get("instruction"),
                    "reference_answer": ex.get("output"),
                    "gold_doc_ids": gold_doc_ids
                }, ensure_ascii=False) + "\n")
            else:
                missing += 1

            enriched.append(ex2)

    (out_dir / "hotel_training_data_with_gold.json").write_text(
        json.dumps(enriched, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("✅ OK")
    print(f"- KB written: {kb_path}")
    print(f"- name map:   {out_dir / 'hotel_name_to_doc_ids.json'}")
    print(f"- train+gold: {out_dir / 'hotel_training_data_with_gold.json'}")
    print(f"- gt eval:    {gt_path}")
    print(f"- gold found for {kept} / {len(train)} examples (missing: {missing})")

if __name__ == "__main__":
    main()
