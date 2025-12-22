#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Any, Tuple


LANG_WORDS = {
    "english", "turkish", "german", "french", "russian", "arabic", "spanish", "italian",
    "dutch", "portuguese", "chinese", "japanese"
}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def strip_accents(s: str) -> str:
    # Türkçe karakterler dahil: unicode normalize + combining kaldır
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = strip_accents(s)
    # & ve benzerlerini boşluk yap
    s = s.replace("&", " ")
    # noktalama -> boşluk
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokens(s: str) -> List[str]:
    return [t for t in norm(s).split(" ") if t]


def build_aliases(hotel_name: str, city: str, filename_stem: str = "") -> List[str]:
    """
    Amaç: kullanıcı 'oli', 'maxx royal', 'voyage belek' gibi kısmi yazınca yakalamak.
    """
    base = norm(hotel_name)
    toks = tokens(hotel_name)

    aliases = set()
    if base:
        aliases.add(base)

    # şehir ekli varyant
    if city:
        aliases.add(norm(f"{hotel_name} {city}"))
        aliases.add(norm(f"{city} {hotel_name}"))

    # ilk 1-4 token kısaltmalar
    for k in range(1, min(5, len(toks) + 1)):
        aliases.add(" ".join(toks[:k]))

    # "hotel", "resort", "spa" gibi suffixleri kırpıp varyantlar
    stop = {"hotel", "hotels", "resort", "spa", "golf", "and", "suites", "suite", "club", "beach"}
    toks_wo_stop = [t for t in toks if t not in stop]
    if toks_wo_stop:
        aliases.add(" ".join(toks_wo_stop))
        aliases.add(" ".join(toks_wo_stop[: min(3, len(toks_wo_stop))]))

    # filename'den de (senin örnek: 673596_Sevgi_Hotel_Kalkan)
    if filename_stem:
        # rakamları at, underscore'ları boşluk yap
        stem = re.sub(r"^\d+[_-]?", "", filename_stem)
        stem = stem.replace("_", " ").replace("-", " ")
        stem = norm(stem)
        if stem:
            aliases.add(stem)
            stoks = stem.split()
            for k in range(1, min(5, len(stoks) + 1)):
                aliases.add(" ".join(stoks[:k]))

    # çok kısa ve anlamsız aliasları temizle
    cleaned = []
    for a in aliases:
        if len(a) < 3:
            continue
        cleaned.append(a)

    return sorted(set(cleaned))


def extract_city(h: Dict[str, Any]) -> str:
    addr = h.get("address") or {}
    city = addr.get("city") or ""
    # bazen ancestors içinde de var
    if not city:
        for anc in (h.get("ancestors") or []):
            if (anc.get("level") or "").lower() == "city":
                city = anc.get("name") or ""
                break
    return city


def extract_languages(h: Dict[str, Any]) -> List[str]:
    # sende diller amenities içinde bazen geçiyor (English, German, Russian...)
    am = h.get("amenities") or []
    langs = []
    for a in am:
        w = norm(str(a))
        if w in LANG_WORDS:
            langs.append(str(a))
    # uniq
    out = []
    seen = set()
    for x in langs:
        k = x.lower().strip()
        if k not in seen:
            out.append(x)
            seen.add(k)
    return out


def build_kb_text(h: Dict[str, Any], max_reviews: int = 4, max_review_chars: int = 600) -> str:
    """
    Retriever ve generator için tek parça “kanıt metni”.
    """
    name = h.get("name", "")
    url = h.get("url", "")
    phone = h.get("phone", "")
    rating = h.get("rating", None)
    review_count = h.get("review_count", None)
    price_level = h.get("price_level", None)
    desc = h.get("description", "") or ""

    addr = h.get("address") or {}
    address_string = addr.get("address_string") or ""
    city = extract_city(h)
    country = addr.get("country") or ""

    ranking = h.get("ranking") or {}
    ranking_string = ranking.get("ranking_string") or ""

    amenities = h.get("amenities") or []
    langs = extract_languages(h)

    subratings = h.get("subratings") or {}
    # subratings dict -> "Location=4.7 | Rooms=4.6 ..."
    sub_parts = []
    for _, sr in subratings.items():
        try:
            nm = sr.get("localized_name") or sr.get("name") or ""
            val = sr.get("value") or ""
            if nm and val:
                sub_parts.append(f"{nm}: {val}")
        except Exception:
            pass

    reviews = h.get("reviews") or []
    rev_parts = []
    for r in reviews[:max_reviews]:
        title = (r.get("title") or "").strip()
        text = (r.get("text") or "").strip()
        rr = r.get("rating", "")
        tdate = r.get("travel_date", "")
        if text:
            if len(text) > max_review_chars:
                text = text[:max_review_chars].rstrip() + "…"
            rev_parts.append(f"- ({rr}/5) {title} [{tdate}]: {text}")

    lines = []
    lines.append(f"OTEL: {name}")
    if city or country:
        lines.append(f"KONUM: {city} / {country}".strip(" /"))
    if address_string:
        lines.append(f"ADRES: {address_string}")
    if phone:
        lines.append(f"TELEFON: {phone}")
    if url:
        lines.append(f"URL: {url}")
    if rating is not None:
        lines.append(f"PUAN: {rating} / 5")
    if review_count is not None:
        lines.append(f"YORUM SAYISI: {review_count}")
    if price_level:
        lines.append(f"FİYAT SEVİYESİ: {price_level}")
    if ranking_string:
        lines.append(f"SIRALAMA: {ranking_string}")

    if sub_parts:
        lines.append("ALT PUANLAR: " + " | ".join(sub_parts[:12]))

    if langs:
        lines.append("KONUŞULAN DİLLER: " + ", ".join(langs))

    if amenities:
        # çok uzamasın diye kırp
        short = amenities[:60]
        lines.append("OLANAKLAR: " + ", ".join(map(str, short)) + (" …" if len(amenities) > 60 else ""))

    if desc:
        lines.append("AÇIKLAMA: " + desc.strip())

    if rev_parts:
        lines.append("ÖRNEK YORUMLAR:")
        lines.extend(rev_parts)

    return "\n".join(lines).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hotels-dir", type=str, required=True, help="detailed_hotels klasörü (239 json)")
    ap.add_argument("--out-dir", type=str, required=True, help="prepared klasörü")
    ap.add_argument("--max-reviews", type=int, default=4)
    args = ap.parse_args()

    hotels_dir = Path(args.hotels_dir)
    out_dir = Path(args.out_dir)

    json_files = sorted([p for p in hotels_dir.glob("*.json") if p.is_file()])
    if not json_files:
        raise SystemExit(f"No json files found in: {hotels_dir}")

    kb_rows: List[Dict[str, Any]] = []
    alias_to_doc_ids: Dict[str, List[str]] = {}

    for p in json_files:
        h = read_json(p)
        doc_id = str(h.get("location_id") or p.stem)

        name = h.get("name") or ""
        city = extract_city(h)

        aliases = build_aliases(name, city, filename_stem=p.stem)
        text = build_kb_text(h, max_reviews=args.max_reviews)

        row = {
            "doc_id": doc_id,
            "title": name,
            "text": text,
            "metadata": {
                "name": name,
                "city": city,
                "country": (h.get("address") or {}).get("country"),
                "url": h.get("url"),
                "phone": h.get("phone"),
                "rating": h.get("rating"),
                "review_count": h.get("review_count"),
            },
            "aliases": aliases,
        }
        kb_rows.append(row)

        for a in aliases:
            alias_to_doc_ids.setdefault(a, [])
            if doc_id not in alias_to_doc_ids[a]:
                alias_to_doc_ids[a].append(doc_id)

    kb_path = out_dir / "hotel_kb_v2.jsonl"
    alias_path = out_dir / "hotel_alias_to_doc_ids_v2.json"

    write_jsonl(kb_path, kb_rows)
    write_json(alias_path, alias_to_doc_ids)

    print(f"[OK] KB(v2) written: {kb_path}")
    print(f"[OK] alias map(v2): {alias_path}")
    print(f"[INFO] docs={len(kb_rows)} aliases={len(alias_to_doc_ids)}")


if __name__ == "__main__":
    main()
