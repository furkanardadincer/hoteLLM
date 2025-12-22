# 11_rag_chat_test_prepared_v10_12.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

# ============================================================
# Config / Mode
# ============================================================
EVAL_MODE = str(os.environ.get("EVAL_MODE", "0")).strip().lower() not in {"", "0", "false", "no"}

# ============================================================
# Normalization
# ============================================================
_TURKISH_CHAR_MAP = str.maketrans({
    "ı": "i", "İ": "i",
    "ş": "s", "Ş": "s",
    "ğ": "g", "Ğ": "g",
    "ü": "u", "Ü": "u",
    "ö": "o", "Ö": "o",
    "ç": "c", "Ç": "c",
})

UNKNOWN = "Bu bilgi veride mevcut değil."

def normalize_text(s: str) -> str:
    s = (s or "").strip()
    s = s.translate(_TURKISH_CHAR_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_raw_for_numbers(s: str) -> str:
    s = (s or "").strip()
    s = s.translate(_TURKISH_CHAR_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    # keep some operators/dots/commas for patterns
    s = re.sub(r"[^a-z0-9\s\+\.,>=]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

# ============================================================
# TR translation for amenities (best-effort)
# ============================================================
PHRASE_TR = {
    "free wifi": "Ücretsiz Wi-Fi",
    "wifi": "Wi-Fi",
    "public wifi": "Ortak alan Wi-Fi",
    "internet": "İnternet",
    "free internet": "Ücretsiz internet",

    "pool": "Havuz",
    "indoor pool": "Kapalı havuz",
    "outdoor pool": "Açık havuz",
    "heated pool": "Isıtmalı havuz",
    "kids pool": "Çocuk havuzu",
    "water park": "Su parkı",
    "aqua park": "Aquapark",
    "waterslide": "Su kaydırağı",

    "restaurant": "Restoran",
    "breakfast": "Kahvaltı",
    "breakfast available": "Kahvaltı",
    "bar": "Bar",
    "bar lounge": "Bar/Lounge",

    "fitness center": "Fitness salonu",
    "gym": "Spor salonu",
    "health club": "Spor salonu",

    "spa": "Spa & wellness",
    "sauna": "Sauna",
    "steam room": "Buhar odası",
    "hammam": "Hamam",
    "turkish bath": "Türk hamamı",

    "beachfront": "Denize sıfır",
    "beach access": "Plaj erişimi",
    "private beach": "Özel plaj",
    "beach": "Plaj",

    "parking": "Otopark",
    "free parking": "Ücretsiz otopark",

    "room service": "Oda servisi",
    "air conditioning": "Klima",
    "non smoking rooms": "Sigara içilmeyen odalar",
    "non smoking hotel": "Sigara içilmeyen otel",

    "shuttle bus service": "Transfer servisi",
    "airport transportation": "Havalimanı transferi",

    "kids activities": "Çocuk aktiviteleri",
    "kids club": "Çocuk kulübü",
    "family rooms": "Aile odaları",
    "wheelchair access": "Engelli erişimi",

    "suites": "Suit odalar",
    "suite": "Suit oda",
    "kitchenette": "Mini mutfak",
    "refrigerator in room": "Odada buzdolabı",

    "pets allowed": "Evcil hayvan kabul edilir",
    "private balcony": "Özel balkon",
}

def to_turkish_phrase(s: str) -> str:
    raw = (s or "").strip()
    if not raw:
        return ""
    n = normalize_text(raw)
    return PHRASE_TR.get(n, raw)

def translate_list(items: List[str], limit: int) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in items:
        tr = to_turkish_phrase(x)
        k = normalize_text(tr)
        if not tr or not k or k in seen:
            continue
        seen.add(k)
        out.append(tr)
        if len(out) >= limit:
            break
    return out

# ============================================================
# Region system (Antalya-focused hints)
# ============================================================
REGION_HINTS = [
    "Kemeragzi", "Guzeloba", "Kundu", "Lara", "Konyaaltı", "Muratpaşa", "Kepez", "Aksu",
    "Belek", "Serik",
    "Kemer",
    "Side", "Manavgat",
    "Alanya",
    "Kaş", "Kalkan",
    "Çıralı", "Cirali",
    "Olympos", "Olimpos",
    "Kumluca", "Finike", "Demre",
    "Antalya",
]

REGION_PRIORITY = [
    "kundu", "lara", "konyaalti", "muratpasa", "kepez", "aksu",
    "belek", "serik",
    "kemer",
    "side", "manavgat",
    "alanya",
    "kalkan", "kas",
    "cirali", "olympos",
    "kumluca", "finike", "demre",
    "antalya",
]

REGION_ALIASES = {
    "cirali": "cirali",
    "çıralı": "cirali",
    "olimpos": "olympos",
    "olympos": "olympos",
    "konyaalti": "konyaalti",
    "konyaaltı": "konyaalti",
    "muratpasa": "muratpasa",
    "muratpaşa": "muratpasa",
    "kas": "kas",
    "kaş": "kas",
    "kundu": "kundu",
    "guzeloba": "guzeloba",
    "kemeragzi": "kemeragzi",
}

REGION_CANONICAL_MAP = {
    "kemeragzi": "kundu",
    "guzeloba": "lara",
    "aksu": "kundu",
}

def canonical_region_norm(x: str) -> str:
    xn = normalize_text(x)
    xn = REGION_ALIASES.get(xn, xn)
    xn = REGION_CANONICAL_MAP.get(xn, xn)
    return xn

def pretty_region_name(region_norm: str) -> str:
    mapping = {
        "cirali": "Çıralı",
        "olympos": "Olympos",
        "konyaalti": "Konyaaltı",
        "muratpasa": "Muratpaşa",
        "kas": "Kaş",
        "kalkan": "Kalkan",
        "kundu": "Kundu",
        "lara": "Lara",
        "side": "Side",
        "manavgat": "Manavgat",
        "belek": "Belek",
        "serik": "Serik",
        "kemer": "Kemer",
        "alanya": "Alanya",
        "kepez": "Kepez",
        "aksu": "Aksu",
        "antalya": "Antalya Merkez",
        "finike": "Finike",
        "kumluca": "Kumluca",
        "demre": "Demre",
    }
    return mapping.get(region_norm, region_norm.title())

def region_candidates_from_text(text: str) -> List[str]:
    if not text:
        return []
    tn = normalize_text(text)
    found: List[str] = []
    for h in REGION_HINTS:
        hn = canonical_region_norm(h)
        if hn and re.search(rf"\b{re.escape(hn)}\b", tn):
            found.append(hn)
    out, seen = [], set()
    for x in found:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def choose_primary_region(regions: List[str]) -> Optional[str]:
    if not regions:
        return None
    rset = set(regions)
    for p in REGION_PRIORITY:
        if p in rset:
            return p
    return regions[0]

# ============================================================
# Prepared KB parsing
# ============================================================
RE_LINE = {
    "name": re.compile(r"(?im)^\s*(?:otel\s*ad[ıi]|hotel\s*name|name)\s*:\s*(.+?)\s*$"),
    "url": re.compile(r"(?im)^\s*(?:url|web\s*sitesi)\s*:\s*(.+?)\s*$"),
    "city": re.compile(r"(?im)^\s*(?:sehir|şehir|city)\s*:\s*(.+?)\s*$"),
    "address": re.compile(r"(?im)^\s*(?:adres|address)\s*:\s*(.+?)\s*$"),
    "rating": re.compile(r"(?im)^\s*(?:puan|rating)\s*:\s*([0-9]+(?:\.[0-9]+)?)"),
    "ranking": re.compile(r"(?im)^\s*(?:siralama|sıralama|ranking)\s*:\s*(.+?)\s*$"),
    "phone": re.compile(r"(?im)^\s*(?:tel|telefon|phone)\s*:\s*(.+?)\s*$"),
    "tags": re.compile(r"(?im)^\s*(?:etiketler|tags)\s*:\s*(.+?)\s*$"),
    "amenities": re.compile(r"(?im)^\s*(?:olanaklar|amenities|features)\s*:\s*(.+?)\s*$"),
    "price": re.compile(r"(?im)^\s*(?:fiyat|price)\s*:\s*(.+?)\s*$"),
    "price_level": re.compile(r"(?im)^\s*(?:fiyat\s*seviyesi|price\s*level)\s*:\s*(.+?)\s*$"),
}

RANKING_PLACE_RE = re.compile(r"(?i)\bhotels?\s+in\s+([A-Za-zÇÖÜĞİŞçöüğiş\-\s\(\)]+)")

def _split_csvish(s: str) -> List[str]:
    if not s:
        return []
    parts = re.split(r"[,;|]\s*|\n+", s.strip())
    return [p.strip() for p in parts if p.strip()]

def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(x) if x is not None else None
    except Exception:
        return None

def _safe_int(x: Any) -> Optional[int]:
    try:
        return int(x) if x is not None else None
    except Exception:
        return None

def _extract_text_payload(obj: Dict[str, Any]) -> str:
    for k in ("context", "text", "content", "document", "doc", "chunk", "passage"):
        if isinstance(obj.get(k), str) and obj.get(k).strip():
            return obj.get(k).strip()
    for k in ("meta", "metadata", "info"):
        if isinstance(obj.get(k), dict):
            d = obj[k]
            for kk in ("context", "text", "content"):
                if isinstance(d.get(kk), str) and d.get(kk).strip():
                    return d.get(kk).strip()
    return ""

def _extract_address(obj: Dict[str, Any]) -> str:
    addr = obj.get("address")
    if isinstance(addr, dict):
        s = addr.get("address_string") or ""
        if s:
            return str(s).strip()
        parts = [addr.get("street1"), addr.get("street2"), addr.get("city"),
                 addr.get("state"), addr.get("postalcode"), addr.get("country")]
        parts = [p for p in parts if p]
        return ", ".join(map(str, parts)).strip()
    if isinstance(addr, str):
        return addr.strip()
    return str(obj.get("address_string") or "").strip()

def extract_place_from_ranking(ranking: str) -> str:
    if not ranking:
        return ""
    m = RANKING_PLACE_RE.search(ranking)
    if not m:
        return ""
    place = (m.group(1) or "").strip()
    place = re.sub(r"\s{2,}", " ", place)
    place = re.sub(r"\s*\(.*?\)\s*$", "", place).strip()
    return place[:60].strip()

@dataclass
class HotelDoc:
    doc_id: str
    name: str
    city: str
    address: str
    rating: Optional[float]
    review_count: Optional[int]
    ranking: str
    phone: str
    url: str
    price: str = ""
    price_level: str = ""
    tags: List[str] = field(default_factory=list)
    amenities: List[str] = field(default_factory=list)
    reviews: List[Dict[str, Any]] = field(default_factory=list)
    raw_text: str = ""
    region: str = ""
    name_norm: str = ""

def parse_doc(obj: Dict[str, Any], fallback_id: int) -> HotelDoc:
    meta: Dict[str, Any] = {}
    for k in ("meta", "metadata", "info"):
        if isinstance(obj.get(k), dict):
            meta.update(obj[k])

    text = _extract_text_payload(obj) or _extract_text_payload(meta)

    name = (obj.get("name") or obj.get("hotel_name") or meta.get("name") or meta.get("hotel_name") or "").strip()
    if not name and text:
        m = RE_LINE["name"].search(text)
        if m:
            name = m.group(1).strip()

    url = (obj.get("url") or meta.get("url") or "").strip()
    if not url and text:
        m = RE_LINE["url"].search(text)
        if m:
            url = m.group(1).strip()

    address = _extract_address(obj) or str(meta.get("address_string") or meta.get("address") or "").strip()
    if not address and text:
        m = RE_LINE["address"].search(text)
        if m:
            address = m.group(1).strip()

    rating = _safe_float(obj.get("rating") if obj.get("rating") is not None else meta.get("rating"))
    review_count = _safe_int(obj.get("review_count") if obj.get("review_count") is not None else meta.get("review_count"))

    ranking = str(obj.get("ranking_string") or obj.get("ranking") or meta.get("ranking_string") or meta.get("ranking") or "").strip()
    if not ranking and text:
        m = RE_LINE["ranking"].search(text)
        if m:
            ranking = m.group(1).strip()

    phone = (obj.get("phone") or meta.get("phone") or "").strip()
    if not phone and text:
        m = RE_LINE["phone"].search(text)
        if m:
            phone = m.group(1).strip()

    price = str(obj.get("price") or meta.get("price") or "").strip()
    if not price and text:
        m = RE_LINE["price"].search(text)
        if m:
            price = m.group(1).strip()

    price_level = str(obj.get("price_level") or meta.get("price_level") or "").strip()
    if not price_level and text:
        m = RE_LINE["price_level"].search(text)
        if m:
            price_level = m.group(1).strip()

    tags = obj.get("tags") if isinstance(obj.get("tags"), list) else (meta.get("tags") if isinstance(meta.get("tags"), list) else [])
    if not tags and text:
        m = RE_LINE["tags"].search(text)
        if m:
            tags = _split_csvish(m.group(1))

    amenities = obj.get("amenities") if isinstance(obj.get("amenities"), list) else (meta.get("amenities") if isinstance(meta.get("amenities"), list) else [])
    if not amenities and text:
        m = RE_LINE["amenities"].search(text)
        if m:
            amenities = _split_csvish(m.group(1))

    reviews = []
    if isinstance(obj.get("reviews"), list):
        reviews = [x for x in obj["reviews"] if isinstance(x, dict)]
    elif isinstance(meta.get("reviews"), list):
        reviews = [x for x in meta["reviews"] if isinstance(x, dict)]

    city = (obj.get("city") or meta.get("city") or "").strip()
    if not city and text:
        m = RE_LINE["city"].search(text)
        if m:
            city = (m.group(1) or "").strip()

    place_from_rank = extract_place_from_ranking(ranking)
    if place_from_rank:
        city = place_from_rank

    doc_id = str(obj.get("location_id") or obj.get("id") or meta.get("location_id") or meta.get("id") or obj.get("doc_id") or fallback_id)

    region_text = " ".join([address or "", ranking or "", text or "", city or ""])
    regions = region_candidates_from_text(region_text)
    primary = choose_primary_region(regions) or canonical_region_norm(city) or "antalya"
    primary = canonical_region_norm(primary)

    return HotelDoc(
        doc_id=doc_id,
        name=name,
        city=city,
        address=address,
        rating=rating,
        review_count=review_count,
        ranking=ranking,
        phone=phone,
        url=url,
        price=price,
        price_level=price_level,
        tags=[t.strip() for t in tags if isinstance(t, str) and t.strip()],
        amenities=[a.strip() for a in amenities if isinstance(a, str) and a.strip()],
        reviews=reviews,
        raw_text=text or "",
        region=primary,
        name_norm=normalize_text(name),
    )

def load_kb_jsonl(path: str) -> List[HotelDoc]:
    docs: List[HotelDoc] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    docs.append(parse_doc(obj, fallback_id=i))
            except Exception:
                continue
    return docs

# ============================================================
# Intents / Patterns
# ============================================================
def contains_greeting(qn: str) -> bool:
    if re.search(r"\b(merhaba|selam|naber|nasilsin|iyi\s+misin|gunaydin|iyi\s+aksamlar|iyi\s+geceler)\b", qn):
        return True
    if qn.startswith("merh") and similarity(qn, "merhaba") >= 0.65:
        return True
    if similarity(qn, "merhaba") >= 0.78:
        return True
    if similarity(qn, "selam") >= 0.78:
        return True
    return False

def is_more_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(daha\s+fazla|daha)\b", qn))

def is_reco_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(otel\s+oner|otel\s+oneri|tavsiye|onerir\s+misin|guzel\s+otel|en\s+iyi\s+otel|top\s+\d+)\b", qn))

def is_all_list_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(tum\s+liste|hepsini\s+goster)\b", qn))

def has_var_mi(qn: str) -> bool:
    return bool(re.search(r"\b(var\s+mi|mevcut\s+mu|mevcut\s+mi)\b", qn))

def has_detail_intent(qn: str) -> bool:
    return bool(re.search(r"\b(detay\w*|hakkinda|bilgi|adres\w*|telefon\w*|web|url|siralama\w*|olanak\w*|imkan\w*|fiyat\w*|price|puan\w*|rating|yorum\w*|degerlendirm\w*|değerlendirm\w*)\b", qn))

def has_reviews_text_intent(qn: str) -> bool:
    if "review" in qn:
        return True
    if "yorum" not in qn and "degerlendirme" not in qn and "değerlendirme" not in qn:
        return False
    return bool(re.search(r"\b(yorumlar\w*\s+(goster|göster|oku|incele)|yorumlar\w*\s+nasil|yorumlar\w*\s+nasıl|yorumlar\w*\s+ne\s+diyor|yorumlar\w*\s+ver|yorumlar\w*\s+paylas)\b", qn))

def is_number_selection(raw: str) -> Optional[int]:
    s = raw.strip()
    if re.fullmatch(r"\d{1,4}", s):
        return int(s)
    m = re.fullmatch(r"(\d{1,4})\s*(?:\.|numara|no|nolu|nci|\.?\s*no)?\s*", s, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    m = re.fullmatch(r"(?:numara|no)\s*(\d{1,4})\s*", s, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None

def is_list_filter_intent(qn: str) -> bool:
    if is_reco_cmd(qn) or is_all_list_cmd(qn):
        return True
    if "olanlari" in qn or "goster" in qn or "liste" in qn or "oner" in qn or "tavsiye" in qn or "top" in qn:
        return True
    if "olsun" in qn:
        return True
    if any(r in qn for r in REGION_PRIORITY) and any(k in qn for k in ["havuz", "wifi", "spa", "plaj", "otopark"]):
        return True
    return False

STOPWORDS_NAME = {
    "otel", "oteli", "otelde", "oteller", "oner", "oneri", "tavsiye", "goster", "gosterir",
    "daha", "fazla", "baska", "bir", "tane", "yorum", "yorumlar", "yorumlarini", "yorumlarını",
    "havuz", "wifi", "spa", "denize", "sifir", "sıfır", "aile", "cocuk", "çocuk",
    "puan", "puani", "puanı", "degerlendirme", "değerlendirme", "fiyat", "var", "mi", "mu", "mü", "mevcut",
    "kiyasla", "karsilastir", "kaç", "kac", "nedir", "ne", "sahip",
    "otelinin", "otelinde", "otelin",
    "bolgesinde", "bölgesinde", "bolge", "bölge",
    "en", "az", "ustu", "uzeri", "ve", "ile", "olsun",
}

def clean_for_name_match(q: str) -> str:
    qn = normalize_text(q)
    toks = [t for t in qn.split() if t and t not in STOPWORDS_NAME]
    return " ".join(toks).strip()

# ============================================================
# Filters parsing
# ============================================================
def parse_min_rating(raw_num: str) -> Optional[float]:
    m = re.search(r"\b([1-5])\s*([.,\s])\s*(\d)\s*(\+|ustu|uzeri|ve\s+uzeri|>=)?\b", raw_num)
    if m:
        return float(f"{m.group(1)}.{m.group(3)}")
    m = re.search(r"(>=)\s*([1-5])(?:[.,\s](\d))?", raw_num)
    if m:
        return float(f"{m.group(2)}.{m.group(3)}") if m.group(3) else float(m.group(2))
    m = re.search(r"\b(en\s+az|min)\s*([1-5])(?:[.,\s](\d))?\b", raw_num)
    if m:
        return float(f"{m.group(2)}.{m.group(3)}") if m.group(3) else float(m.group(2))
    return None

def parse_min_reviews(raw_num: str) -> Optional[int]:
    m = re.search(r"\b(\d{2,7})\s*\+\s*(yorum|degerlendirme|değerlendirme)\b", raw_num)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(en\s+az|min|>=)\s*(\d{2,7})\s*(yorum|degerlendirme|değerlendirme)\b", raw_num)
    if m:
        return int(m.group(2))
    m = re.search(r"\b(\d{2,7})\s*(yorum|degerlendirme|değerlendirme)\s*(ve\s+uzeri|uzeri|ustu)\b", raw_num)
    if m:
        return int(m.group(1))
    return None

def parse_top_n(qn: str) -> Optional[int]:
    m = re.search(r"\btop\s+(\d{1,2})\b", qn)
    if m:
        return int(m.group(1))
    m = re.search(r"\ben\s+iyi\s+(\d{1,2})\b", qn)
    if m:
        return int(m.group(1))
    return None

def parse_sort_pref(qn: str) -> str:
    if "en cok yorum" in qn or "en çok yorum" in qn or "yorum sayisi" in qn or "yorum sayısı" in qn:
        return "reviews"
    return "score"

# ============================================================
# Scoring / amenities
# ============================================================
def fmt_rating_line(r: Optional[float], rc: Optional[int]) -> str:
    if r is None:
        return ""
    if rc is not None:
        return f"{r:.1f}/5.0 — {rc} değerlendirme"
    return f"{r:.1f}/5.0"

def score_for_sort(h: HotelDoc) -> Tuple[float, int]:
    r = h.rating or 0.0
    rc = h.review_count or 0
    penalty = 0.30 if rc < 30 else 0.0
    return (r - penalty, rc)

AMENITY_MAP = {
    "havuz": ["pool", "indoor pool", "outdoor pool", "kids pool", "water park", "aqua park", "waterslide"],
    "wifi": ["wifi", "free wifi", "internet", "free internet", "public wifi"],
    "spa": ["spa", "sauna", "steam room", "hammam", "turkish bath"],
    "denize_sifir": ["beachfront"],
    "plaj": ["beach access", "private beach", "beachfront", "beach"],
    "otopark": ["parking", "free parking"],
    "fitness": ["fitness center", "gym", "health club"],
    "restoran": ["restaurant"],
    "kids": ["kids club", "kids activities", "family rooms"],
}

def extract_amenity_keys_multi(qn: str) -> List[str]:
    keys = []
    if "havuz" in qn:
        keys.append("havuz")
    if "wifi" in qn or "wi fi" in qn or "internet" in qn:
        keys.append("wifi")
    if "spa" in qn or "hamam" in qn or "sauna" in qn:
        keys.append("spa")
    if ("denize" in qn and "sifir" in qn) or ("denize sifir" in qn) or ("beachfront" in qn):
        keys.append("denize_sifir")
    if "plaj" in qn or "sahil" in qn or "beach" in qn:
        keys.append("plaj")
    if "otopark" in qn:
        keys.append("otopark")
    if "fitness" in qn or "gym" in qn or "spor" in qn:
        keys.append("fitness")
    if "restoran" in qn or "restaurant" in qn:
        keys.append("restoran")
    if "kids" in qn or "cocuk" in qn or "çocuk" in qn:
        keys.append("kids")

    out, seen = [], set()
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out

def human_key_tr(k: str) -> str:
    return {
        "havuz": "havuz",
        "wifi": "Wi-Fi / internet",
        "spa": "spa",
        "denize_sifir": "denize sıfır",
        "plaj": "plaj",
        "otopark": "otopark",
        "fitness": "fitness",
        "restoran": "restoran",
        "kids": "çocuk olanakları",
    }.get(k, k)

def amenity_exists(h: HotelDoc, key: str) -> Optional[bool]:
    if not key or key not in AMENITY_MAP:
        return None
    aset = {normalize_text(a) for a in (h.amenities or [])}
    targets = [normalize_text(x) for x in AMENITY_MAP[key]]
    if any(t in aset for t in targets):
        return True
    rt = normalize_text(h.raw_text)
    if any(t in rt for t in targets):
        return True
    return None

# ============================================================
# Session state
# ============================================================
@dataclass
class SessionState:
    last_page_size: int = 5
    last_list: List[str] = field(default_factory=list)
    last_offset: int = 0
    last_selected: str = ""
    last_region: str = ""
    last_city_norm: str = ""
    last_filters: Dict[str, Any] = field(default_factory=dict)
    last_retrieved_doc_ids: List[str] = field(default_factory=list)

# ============================================================
# Chat engine
# ============================================================
class PreparedHotelChat:
    def __init__(self, docs: List[HotelDoc]):
        self.docs = docs
        self.by_id: Dict[str, HotelDoc] = {d.doc_id: d for d in docs}

        self.region_index: Dict[str, List[str]] = {}
        for d in docs:
            r = d.region or "antalya"
            self.region_index.setdefault(r, []).append(d.doc_id)

        # dynamic city index (for general/global list queries)
        self.city_index: Dict[str, List[str]] = {}
        for d in docs:
            cn = normalize_text(d.city)
            if cn:
                self.city_index.setdefault(cn, []).append(d.doc_id)
        self.city_names: List[str] = sorted(self.city_index.keys(), key=lambda x: len(x), reverse=True)

        self._name_list: List[Tuple[str, str]] = [(d.doc_id, d.name_norm) for d in docs]

    # -----------------------------
    # list_filter: strict region scope helpers (v10_12)
    # -----------------------------
    REGION_SCOPE_MAP: Dict[str, List[str]] = {
        # "antalya bölgesi" = Antalya merkez (resort bölgeleri hariç)
        "antalya": ["antalya", "muratpasa", "konyaalti", "lara", "kundu", "kepez", "aksu"],
        # manavgat isteklerinde Side da çoğu zaman aynı havuzda değerlendirilir
        "manavgat": ["manavgat", "side"],
        # olympos/cirali genelde iç içe
        "olympos": ["olympos", "cirali"],
        # belek isteklerinde serik de eşlenebilir (bazı KB’lerde)
        "belek": ["belek", "serik"],

        # defaults
        "muratpasa": ["muratpasa"],
        "kemer": ["kemer"],
        "kalkan": ["kalkan"],
        "kas": ["kas"],
        "cirali": ["cirali"],
        "side": ["side"],
        "serik": ["serik"],
        "konyaalti": ["konyaalti"],
        "lara": ["lara"],
        "kundu": ["kundu"],
        "kepez": ["kepez"],
        "aksu": ["aksu"],
        "alanya": ["alanya"],
        "finike": ["finike"],
        "kumluca": ["kumluca"],
        "demre": ["demre"],
    }

    ANTALYA_RESORT_REGIONS = {
        "belek", "serik", "kemer", "manavgat", "side", "alanya",
        "kalkan", "kas", "olympos", "cirali", "finike", "kumluca", "demre"
    }

    def _doc_blob_norm(self, h: HotelDoc) -> str:
        return normalize_text(" ".join([h.city or "", h.address or "", h.ranking or "", h.raw_text or ""]))

    def _base_ids_for_list_filter_region(self, region_norm: str) -> List[str]:
        """
        list_filter için 'bölge'yi daha strict ele al:
        - önce doc.region eşleşmesi (scope)
        - sonra blob içinde geçiyorsa ekle (özellikle muratpasa/kaleici gibi)
        - antalya için resort bölgelerini dışla
        """
        region_norm = canonical_region_norm(region_norm)
        scopes = self.REGION_SCOPE_MAP.get(region_norm, [region_norm])
        scopes = [canonical_region_norm(x) for x in scopes if x]
        scopes_set = set(scopes)

        base: List[str] = []

        # 1) region_index üzerinden: doc.region in scope
        for r in scopes:
            base.extend(self.region_index.get(r, []))

        # 2) blob match ile genişlet
        for d in self.docs:
            if d.doc_id in base:
                continue
            blob = self._doc_blob_norm(d)

            if region_norm == "muratpasa":
                # Kaleiçi genelde Muratpaşa içinde sayılır
                if ("muratpasa" in blob) or ("kaleici" in blob):
                    base.append(d.doc_id)
                continue

            if region_norm == "antalya":
                # Antalya merkez sorgusunda blob match ile genişletmek belek/kemer sızıntısı yapıyor.
                # Sadece scope içindeki region'lara izin ver.
                if d.region in scopes_set:
                    base.append(d.doc_id)
                continue

            # diğer bölgelerde blob match kabul
            if any(re.search(rf"\b{re.escape(r)}\b", blob) for r in scopes):
                base.append(d.doc_id)

        # 3) Antalya merkez sorgusunda resort bölgelerini ayıkla
        if region_norm == "antalya":
            filtered: List[str] = []
            for doc_id in base:
                h = self.by_id.get(doc_id)
                if not h:
                    continue
                if (h.region or "") in self.ANTALYA_RESORT_REGIONS:
                    continue
                filtered.append(doc_id)
            base = filtered

        # uniq
        out, seen = [], set()
        for x in base:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    # -----------------------------
    # Query parsing helpers
    # -----------------------------
    def _find_region_from_query(self, qn: str) -> Optional[str]:
        regs = region_candidates_from_text(qn)
        if not regs:
            return None
        return choose_primary_region(regs)

    def _find_city_from_query(self, qn: str) -> Optional[str]:
        if not qn:
            return None
        for cn in self.city_names:
            if cn and re.search(rf"\b{re.escape(cn)}\b", qn):
                return cn
        return None

    def _best_hotel_match(self, q: str) -> Optional[HotelDoc]:
        key = clean_for_name_match(q)
        if not key:
            return None

        best_id: Optional[str] = None
        best = 0.0
        for doc_id, name_norm in self._name_list:
            if not name_norm:
                continue
            s = similarity(key, name_norm)
            ktoks = key.split()
            if ktoks and all(t in name_norm for t in ktoks):
                s = max(s, 0.90)
            if s > best:
                best = s
                best_id = doc_id

        if best_id and best >= 0.68:
            return self.by_id.get(best_id)
        return None

    # -----------------------------
    # Answer formatters
    # -----------------------------
    def _format_single_fact(self, h: HotelDoc, qn: str) -> str:
        if "puan" in qn or "rating" in qn:
            if h.rating is None:
                return UNKNOWN
            line = fmt_rating_line(h.rating, h.review_count)
            return f"{h.name} — {line}" if line else UNKNOWN

        if ("kac degerlendirme" in qn) or ("kaç değerlendirme" in qn) or ("yorum say" in qn) or ("degerlendirme" in qn) or ("değerlendirme" in qn):
            if h.review_count is None:
                return UNKNOWN
            return f"{h.name} — {h.review_count} değerlendirme"

        if "siralama" in qn or "sıralama" in qn or "ranking" in qn:
            return f"{h.name} — {h.ranking}" if h.ranking else UNKNOWN

        if "adres" in qn or "address" in qn:
            return f"{h.name} — {h.address}" if h.address else UNKNOWN

        if "telefon" in qn or "tel" in qn or "phone" in qn:
            return f"{h.name} — {h.phone}" if h.phone else UNKNOWN

        if "url" in qn or "web" in qn:
            return f"{h.name} — {h.url}" if h.url else UNKNOWN

        if "olanak" in qn or "imkan" in qn or "amenit" in qn or "features" in qn:
            if not h.amenities:
                return UNKNOWN
            items = translate_list(h.amenities, limit=15)
            if not items:
                return UNKNOWN
            return f"{h.name} — " + ", ".join(items)

        if h.rating is None:
            return UNKNOWN
        line = fmt_rating_line(h.rating, h.review_count)
        return f"{h.name} — {line}" if line else UNKNOWN

    def _answer_amenity_yesno(self, h: HotelDoc, qn: str) -> str:
        keys = extract_amenity_keys_multi(qn)
        if not keys:
            return UNKNOWN
        k = keys[0]
        ex = amenity_exists(h, k)
        if ex is True:
            return "Evet"
        return UNKNOWN

    def _list_filter(self, q: str, qn: str, state: SessionState) -> Tuple[str, List[str]]:
        region = self._find_region_from_query(qn) or state.last_region
        city_norm = self._find_city_from_query(qn) or state.last_city_norm

        raw_num = normalize_raw_for_numbers(q)
        min_reviews = parse_min_reviews(raw_num)
        min_rating = parse_min_rating(raw_num)
        keys = extract_amenity_keys_multi(qn)
        topn = parse_top_n(qn) or state.last_page_size
        sort_pref = parse_sort_pref(qn)

        # base_ids selection (v10_12: strict scope for list_filter)
        base_ids: List[str] = []
        scope_label = ""
        if region:
            base_ids = self._base_ids_for_list_filter_region(region)
            scope_label = f"Bölge: {pretty_region_name(region)}"
        elif city_norm and city_norm in self.city_index:
            base_ids = list(self.city_index.get(city_norm, []))
            scope_label = f"Şehir: {city_norm.title()}"
        else:
            if EVAL_MODE:
                return (UNKNOWN, [])
            # interactive fallback: global list
            base_ids = [d.doc_id for d in self.docs]
            scope_label = "Genel"

        def apply_filters(ids: List[str], mr: Optional[int], mrat: Optional[float], ks: List[str]) -> List[HotelDoc]:
            out: List[HotelDoc] = []
            for doc_id in ids:
                h = self.by_id.get(doc_id)
                if not h:
                    continue
                if mr is not None:
                    if h.review_count is None or h.review_count < mr:
                        continue
                if mrat is not None:
                    if h.rating is None or h.rating < mrat:
                        continue
                ok = True
                for k in ks:
                    if amenity_exists(h, k) is not True:
                        ok = False
                        break
                if not ok:
                    continue
                out.append(h)
            return out

        # strict
        candidates: List[HotelDoc] = apply_filters(base_ids, min_reviews, min_rating, keys)

        # fallback 1: min_reviews'i gevşet
        if not candidates and min_reviews is not None:
            candidates = apply_filters(base_ids, None, min_rating, keys)

        # fallback 2: amenity'i gevşet (sadece bölge/şehir + rating)
        if not candidates and keys:
            candidates = apply_filters(base_ids, None, min_rating, [])

        # sorting (v10_12: list_filter için review_count öncelikli)
        candidates.sort(key=lambda x: ((x.review_count or 0), (x.rating or 0.0)), reverse=True)

        same_filter = (
            state.last_region == (region or "")
            and state.last_city_norm == (city_norm or "")
            and state.last_filters == {"min_reviews": min_reviews, "min_rating": min_rating, "keys": keys, "sort": sort_pref}
        )
        if is_more_cmd(qn) and state.last_list and same_filter:
            state.last_offset += topn
        else:
            state.last_offset = 0

        slice_docs = candidates[state.last_offset: state.last_offset + topn]
        shown_ids = [d.doc_id for d in slice_docs]

        # store state
        state.last_region = region or ""
        state.last_city_norm = city_norm or ""
        state.last_filters = {"min_reviews": min_reviews, "min_rating": min_rating, "keys": keys, "sort": sort_pref}
        state.last_list = [d.doc_id for d in candidates]
        state.last_selected = ""

        if not slice_docs:
            return (UNKNOWN, [])

        # render
        lines: List[str] = []
        header_bits: List[str] = []
        if scope_label:
            header_bits.append(scope_label)
        if keys:
            header_bits.append("Filtre: " + ", ".join(human_key_tr(k) for k in keys))
        if min_reviews is not None:
            header_bits.append(f"Min. yorum: {min_reviews}")
        if min_rating is not None:
            header_bits.append(f"Min. puan: {min_rating:.1f}")
        if header_bits:
            lines.append(" | ".join(header_bits))

        for i, h in enumerate(slice_docs, start=1):
            line = fmt_rating_line(h.rating, h.review_count)
            if line:
                lines.append(f"{i}) {h.name} — {line}")
            else:
                lines.append(f"{i}) {h.name}")

        lines.append("İstersen listeden numara yazarak otel seçebilirsin. (örn: 1)")
        return ("\n".join(lines), shown_ids)

    def _select_from_last_list(self, idx: int, state: SessionState) -> Optional[HotelDoc]:
        if idx <= 0:
            return None
        if not state.last_list:
            return None
        pos = idx - 1 + state.last_offset
        if pos < 0 or pos >= len(state.last_list):
            return None
        doc_id = state.last_list[pos]
        state.last_selected = doc_id
        return self.by_id.get(doc_id)

    def _format_detail(self, h: HotelDoc) -> str:
        parts = [
            f"{h.name}",
            f"Bölge: {pretty_region_name(h.region)}" if h.region else "",
        ]
        if h.rating is not None:
            parts.append(fmt_rating_line(h.rating, h.review_count))
        if h.ranking:
            parts.append(f"Sıralama: {h.ranking}")
        if h.address:
            parts.append(f"Adres: {h.address}")
        if h.phone:
            parts.append(f"Telefon: {h.phone}")
        if h.url:
            parts.append(f"URL: {h.url}")
        if h.amenities:
            parts.append("Olanaklar: " + ", ".join(translate_list(h.amenities, limit=12)))
        if h.price:
            parts.append(f"Fiyat: {h.price}")
        if h.price_level:
            parts.append(f"Fiyat seviyesi: {h.price_level}")
        return "\n".join([p for p in parts if p]) if parts else UNKNOWN

    def answer(self, q: str, state: SessionState) -> str:
        raw = (q or "").strip()
        qn = normalize_text(raw)

        # reset retrieved per turn
        state.last_retrieved_doc_ids = []

        if not raw:
            return "Hangi şehir/ilçe ya da otel hakkında bilgi istersin?"

        if contains_greeting(qn):
            return "Merhaba! 🙂 Hangi şehir/ilçe ya da otel hakkında bilgi istersin?"

        # number selection from last list
        sel = is_number_selection(raw)
        if sel is not None:
            h = self._select_from_last_list(sel, state)
            if not h:
                return "Bu numaraya karşılık gelen bir otel yok. Listeden 1,2,3... gibi bir numara seçebilir misin?"
            state.last_retrieved_doc_ids = [h.doc_id]
            return self._format_detail(h)

        # try hotel match first (helps amenity_yesno)
        h = self._best_hotel_match(raw)
        if h:
            # amenity yes/no
            if has_var_mi(qn) and extract_amenity_keys_multi(qn):
                state.last_retrieved_doc_ids = [h.doc_id]
                return self._answer_amenity_yesno(h, qn)

            # detail intent
            if has_detail_intent(qn) or has_reviews_text_intent(qn):
                state.last_retrieved_doc_ids = [h.doc_id]
                if "detay" in qn:
                    return self._format_detail(h)
                return self._format_single_fact(h, qn)

            # default
            state.last_retrieved_doc_ids = [h.doc_id]
            return self._format_single_fact(h, qn)

        # list filter intent
        if is_list_filter_intent(qn):
            ans, shown_ids = self._list_filter(raw, qn, state)
            state.last_retrieved_doc_ids = list(shown_ids)
            return ans

        # region hint fallback (interactive guidance)
        reg = self._find_region_from_query(qn)
        if reg and reg in REGION_PRIORITY:
            return f"{pretty_region_name(reg)} için hangi filtreyle liste istersin? (örn: 'havuzlu otel öner en az 500 yorum')"

        return UNKNOWN

# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", required=True, help="hotel_kb_v2.jsonl path")
    args = ap.parse_args()

    docs = load_kb_jsonl(args.kb)
    chat = PreparedHotelChat(docs)
    state = SessionState(last_page_size=5)

    print("RAG CHAT (prepared KB - v10_12)")
    print("Çıkış: quit / çık")
    while True:
        q = input("\n🔍 Sorunuz: ").strip()
        if not q:
            continue
        if q.lower() in {"quit", "cik", "çık", "exit"}:
            break
        out = chat.answer(q, state)
        print("\n💬 CEVAP:\n" + str(out))

if __name__ == "__main__":
    main()
