# otellm/08_make_rag_kb.py
# RAG için: ham otel jsonlarından compact KB üretir (doc_text + facts)
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

WS_RE = re.compile(r"\s+")

def norm_ws(s: str) -> str:
    s = (s or "").strip()
    s = WS_RE.sub(" ", s)
    return s

def safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def pick_city(h: Dict[str, Any]) -> str:
    # öncelik: address.city -> ancestors City -> ""
    city = safe_get(h, ["address", "city"], "") or ""
    city = norm_ws(city)
    if city:
        return city
    for a in h.get("ancestors", []) or []:
        if a.get("level") == "City" and a.get("name"):
            return norm_ws(a["name"])
    return ""

def pick_country(h: Dict[str, Any]) -> str:
    c = safe_get(h, ["address", "country"], "") or ""
    c = norm_ws(c)
    if c:
        return c
    for a in h.get("ancestors", []) or []:
        if a.get("level") == "Country" and a.get("name"):
            return norm_ws(a["name"])
    return ""

def short_list(xs: List[str], max_n: int) -> List[str]:
    out = []
    seen = set()
    for x in xs or []:
        x = norm_ws(str(x))
        if not x:
            continue
        k = x.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(x)
        if len(out) >= max_n:
            break
    return out

def clip(s: str, max_chars: int) -> str:
    s = norm_ws(s)
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"

def build_facts(h: Dict[str, Any], max_amenities: int, max_reviews: int, max_review_chars: int) -> Tuple[str, str]:
    name = norm_ws(h.get("name", ""))
    url = norm_ws(h.get("url", ""))
    rating = h.get("rating", None)
    review_count = h.get("review_count", None)
    phone = norm_ws(h.get("phone", ""))
    addr = norm_ws(safe_get(h, ["address", "address_string"], "") or "")
    city = pick_city(h)
    country = pick_country(h)
    ranking_str = norm_ws(safe_get(h, ["ranking", "ranking_string"], "") or "")

    amenities = short_list(h.get("amenities", []) or [], max_amenities)

    # reviews: sadece birkaç tanesi (çok uzatmayalım)
    reviews_txt = []
    for r in (h.get("reviews", []) or [])[:max_reviews]:
        rt = r.get("rating", "")
        title = norm_ws(r.get("title", ""))
        text = clip(r.get("text", ""), max_review_chars)
        if text:
            if title:
                reviews_txt.append(f"- ({rt}/5) {title}: {text}")
            else:
                reviews_txt.append(f"- ({rt}/5) {text}")

    # facts: prompt’a koymak için “etiketli” kısa bilgi
    facts_lines = []
    if name: facts_lines.append(f"Otel Adı: {name}")
    if url: facts_lines.append(f"URL: {url}")
    if city or country: facts_lines.append(f"Konum: {city}{', ' if city and country else ''}{country}")
    if addr: facts_lines.append(f"Adres: {addr}")
    if rating is not None: facts_lines.append(f"Puan: {rating}/5.0")
    if review_count is not None: facts_lines.append(f"Yorum Sayısı: {review_count}")
    if ranking_str: facts_lines.append(f"Sıralama: {ranking_str}")
    if phone: facts_lines.append(f"Telefon: {phone}")
    if amenities: facts_lines.append("Öne çıkan olanaklar: " + ", ".join(amenities))
    if reviews_txt:
        facts_lines.append("Örnek yorumlar:")
        facts_lines.extend(reviews_txt)

    facts = "\n".join(facts_lines).strip()

    # doc_text: retriever embedding için tek metin (facts + description kırpılmış)
    desc = clip(h.get("description", ""), 700)
    doc_text_parts = []
    if name: doc_text_parts.append(name)
    if city: doc_text_parts.append(city)
    if country: doc_text_parts.append(country)
    if ranking_str: doc_text_parts.append(ranking_str)
    if rating is not None and review_count is not None:
        doc_text_parts.append(f"Rating {rating}/5 ({review_count} reviews)")
    if desc:
        doc_text_parts.append(desc)
    if amenities:
        doc_text_parts.append("Amenities: " + ", ".join(amenities))
    if reviews_txt:
        doc_text_parts.append("Reviews: " + " ".join(reviews_txt[:2]))

    doc_text = norm_ws(" | ".join(doc_text_parts))
    return facts, doc_text

def iter_hotel_files(hotels_dir: Path):
    for p in sorted(hotels_dir.glob("*.json")):
        try:
            yield p, json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hotels-dir", required=True, help="detailed_hotels klasörü")
    ap.add_argument("--out-dir", required=True, help="prepared klasörü")
    ap.add_argument("--max-amenities", type=int, default=30)
    ap.add_argument("--max-reviews", type=int, default=4)
    ap.add_argument("--max-review-chars", type=int, default=350)
    args = ap.parse_args()

    hotels_dir = Path(args.hotels_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kb_path = out_dir / "hotel_kb_rag.jsonl"
    meta_path = out_dir / "hotel_meta_rag.json"

    docs = []
    meta = {}

    for p, h in iter_hotel_files(hotels_dir):
        doc_id = str(h.get("location_id", "")).strip()
        if not doc_id:
            continue

        facts, doc_text = build_facts(
            h,
            max_amenities=args.max_amenities,
            max_reviews=args.max_reviews,
            max_review_chars=args.max_review_chars,
        )

        doc = {
            "doc_id": doc_id,
            "title": norm_ws(h.get("name", "")),
            "city": pick_city(h),
            "country": pick_country(h),
            "url": norm_ws(h.get("url", "")),
            "facts": facts,
            "doc_text": doc_text,  # retriever embedding için
        }
        docs.append(doc)

        meta[doc_id] = {
            "name": doc["title"],
            "city": doc["city"],
            "country": doc["country"],
            "url": doc["url"],
            "rating": h.get("rating", None),
            "review_count": h.get("review_count", None),
            "address": norm_ws(safe_get(h, ["address", "address_string"], "") or ""),
            "phone": norm_ws(h.get("phone", "")),
            "ranking": norm_ws(safe_get(h, ["ranking", "ranking_string"], "") or ""),
        }

    with kb_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] wrote KB:   {kb_path} (docs={len(docs)})")
    print(f"[OK] wrote META: {meta_path}")

if __name__ == "__main__":
    main()
