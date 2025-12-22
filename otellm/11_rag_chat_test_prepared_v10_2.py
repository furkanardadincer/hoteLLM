# 11_rag_chat_test_prepared_v10_2.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple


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
# Region system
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

RANK_OVERRIDE_REGIONS = {
    "kemer", "belek", "serik",
    "side", "manavgat",
    "alanya",
    "kas", "kalkan",
    "finike", "kumluca", "demre",
    "cirali", "olympos",
    "kundu",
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

    if place_from_rank:
        rank_region = canonical_region_norm(place_from_rank)
        if rank_region in RANK_OVERRIDE_REGIONS:
            primary = rank_region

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


def is_more_detail_cmd(qn: str) -> bool:
    return ("daha fazla detay" in qn) or ("daha fazla bilgi" in qn) or ("detayli" in qn) or ("detayli bilgi" in qn) or (qn == "detay")


def is_more_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(daha\s+fazla|daha)\b", qn))


def is_another_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(baska|baska\s+otel|baska\s+bir)\b", qn))


def is_reco_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(otel\s+oner|otel\s+oneri|tavsiye|onerir\s+misin|guzel\s+otel|en\s+iyi\s+otel|top\s+\d+)\b", qn))


def is_all_list_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(tum\s+liste|hepsini\s+goster)\b", qn))


def is_filter_clear_cmd(qn: str) -> bool:
    return bool(re.search(r"\bfil\w*\s*(kaldir|kaldır|temizle)\b", qn))


def has_var_mi(qn: str) -> bool:
    return bool(re.search(r"\b(var\s+mi|mevcut\s+mu|mevcut\s+mi|mi)\b", qn))


# v10_2: daha geniş detay intent
def has_detail_intent(qn: str) -> bool:
    return bool(re.search(r"\b(detay\w*|hakkinda|bilgi|adres\w*|telefon\w*|web|url|siralama\w*|olanak\w*|imkan\w*|fiyat\w*|price|puan\w*|rating|yorum\w*|degerlendirm\w*|değerlendirm\w*)\b", qn))


def wants_rating_fact(qn: str) -> bool:
    return bool(re.search(r"\b(puan\w*|rating)\b", qn))


def wants_review_count_fact(qn: str) -> bool:
    return bool(re.search(r"\b(kac\s+degerlendirme|kaç\s+değerlendirme|kac\s+yorum|kaç\s+yorum|yorum\s+sayisi|yorum\s+sayısı|degerlendirme\s+sayisi|değerlendirme\s+sayısı)\b", qn))


def wants_all_amenities(qn: str) -> bool:
    return bool(re.search(r"\b(tum\s+olanak\w*|tüm\s+olanak\w*|olanaklarin\s+tamam\w*|tum\s+imkan\w*|tüm\s+imkan\w*)\b", qn))


def has_reviews_text_intent(qn: str) -> bool:
    if "review" in qn:
        return True
    if "yorum" not in qn and "degerlendirme" not in qn and "değerlendirme" not in qn:
        return False
    return bool(re.search(r"\b(yorumlar\w*\s+(goster|göster|oku|incele)|yorumlar\w*\s+nasil|yorumlar\w*\s+nasıl|yorumlar\w*\s+ne\s+diyor|yorumlar\w*\s+ver|yorumlar\w*\s+paylas)\b", qn))


def asks_family(qn: str) -> bool:
    has_family_word = bool(re.search(r"\b(aile\w*|cocuk\w*|kids)\b", qn))
    has_judgement = bool(re.search(r"\b(uygun|dostu|friendly)\b", qn))
    return has_family_word and has_judgement


def looks_like_family_question(qn: str) -> bool:
    return bool(re.search(r"\b(aileyle|cocukla|uygun\s*mu|uygun\s*mi)\b", qn))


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


def is_compare_intent(qn: str) -> bool:
    return bool(re.search(r"\b(kiyasla|karsilastir|karisilastir|vs|versus)\b", qn))


def is_list_filter_intent(qn: str) -> bool:
    if is_reco_cmd(qn) or is_all_list_cmd(qn):
        return True
    if "olanlari" in qn or "goster" in qn or "liste" in qn or "oner" in qn or "tavsiye" in qn or "top" in qn:
        return True
    if "olsun" in qn:
        return True
    return False


STOPWORDS_NAME = {
    "otel", "oteli", "otelde", "oteller", "oner", "oneri", "tavsiye", "goster", "gosterir",
    "daha", "fazla", "baska", "bir", "tane", "yorum", "yorumlar", "yorumlarini", "yorumlarını",
    "havuz", "wifi", "spa", "denize", "sifir", "sıfır", "aile", "cocuk", "çocuk",
    "puan", "puani", "puanı", "degerlendirme", "değerlendirme", "fiyat", "var", "mi", "mu", "mü", "mevcut",
    "kiyasla", "karsilastir", "kaç", "kac", "nedir", "ne", "sahip",
    "otelinin", "otelinde", "otelin",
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


def parse_two_numbers_for_compare(qn: str) -> Optional[Tuple[int, int]]:
    m = re.search(r"\b(\d{1,3})\s*(ve|ile|,)\s*(\d{1,3})\b", qn)
    if m:
        return int(m.group(1)), int(m.group(3))
    return None


def split_two_names(raw: str) -> Optional[Tuple[str, str]]:
    s = raw.strip()
    for sep in [" ve ", " ile ", " vs ", " versus "]:
        if sep in normalize_text(s):
            parts = re.split(r"\b(?:ve|ile|vs|versus)\b", s, maxsplit=1, flags=re.IGNORECASE)
            parts = [p.strip() for p in parts if p.strip()]
            if len(parts) >= 2:
                return parts[0], parts[1]
    return None


# ============================================================
# Scoring / features
# ============================================================
def fmt_rating(r: Optional[float], rc: Optional[int]) -> str:
    if r is None:
        return "Puan: Bu bilgi veride mevcut değil."
    if rc is not None:
        return f"Puan: {r:.1f}/5.0 ({rc} değerlendirme)"
    return f"Puan: {r:.1f}/5.0"


def score_for_sort(h) -> Tuple[float, int]:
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


def amenity_exists(h, key: str, structured_only: bool = False) -> Optional[bool]:
    if not key or key not in AMENITY_MAP:
        return None
    aset = {normalize_text(a) for a in h.amenities}
    targets = [normalize_text(x) for x in AMENITY_MAP[key]]
    if any(t in aset for t in targets):
        return True
    if not structured_only:
        rt = normalize_text(h.raw_text)
        if any(t in rt for t in targets):
            return True
    return False


def is_family_friendly(h) -> Optional[bool]:
    tags_norm = {normalize_text(t.replace("_", " ")) for t in h.tags}
    am_norm = {normalize_text(a) for a in h.amenities}
    yes_signals = {"kids friendly", "family friendly", "kids club", "kids activities", "family rooms", "babysitting"}
    if any(s in tags_norm for s in yes_signals):
        return True
    if any(("kids" in x) or ("family" in x) or ("babysit" in x) for x in am_norm):
        return True
    return None


def extract_review_samples(h, k: int = 3) -> List[str]:
    out: List[str] = []

    if h.reviews:
        def key(x: Dict[str, Any]) -> str:
            return str(x.get("published_date") or x.get("date") or "")
        rv_sorted = sorted(h.reviews, key=key, reverse=True)[:k]
        for r in rv_sorted:
            title = (r.get("title") or "").strip()
            rating = r.get("rating")
            text = (r.get("text") or r.get("content") or "").strip()
            text = re.sub(r"\s+", " ", text)
            snippet = text[:260] + ("..." if len(text) > 260 else "")
            if rating is not None:
                out.append(f"- ({rating}/5) {title}: {snippet}".strip())
            else:
                out.append(f"- {title}: {snippet}".strip())
        return out

    rt = h.raw_text or ""
    pattern = re.compile(r"\(\s*([1-5])\s*/\s*5\s*\)\s*(.+?)\s*\[(\d{4}-\d{2}-\d{2})\]", re.S)
    matches = pattern.findall(rt)
    if matches:
        for (star, body, date) in matches[:k]:
            body = re.sub(r"\s+", " ", body).strip()
            body = body[:260] + ("..." if len(body) > 260 else "")
            out.append(f"- ({star}/5) [{date}] {body}")
        return out

    return []


# ============================================================
# Session State
# ============================================================
@dataclass
class SessionState:
    pending_province_norm: Optional[str] = None
    last_region: Optional[str] = None
    last_base_list_ids: List[int] = field(default_factory=list)
    last_list_ids: List[int] = field(default_factory=list)
    last_offset: int = 0
    last_page_size: int = 5
    last_hotel_idx: Optional[int] = None
    last_filters_desc: str = ""
    last_sort_pref: str = "score"


# ============================================================
# Chat Engine
# ============================================================
class PreparedHotelChat:
    def __init__(self, docs: List[HotelDoc]):
        self.docs = docs

        self.name_index: List[Tuple[int, str]] = []
        for i, d in enumerate(docs):
            nn = normalize_text(d.name)
            if nn:
                self.name_index.append((i, nn))

        self.region_index: Dict[str, List[int]] = {}
        for i, d in enumerate(docs):
            rn = canonical_region_norm(d.region or d.city or "antalya")
            self.region_index.setdefault(rn, []).append(i)

        for rn in list(self.region_index.keys()):
            self.region_index[rn] = sorted(list(set(self.region_index[rn])))

        self.region_norms = set(self.region_index.keys())

    def _docid(self, idx: int) -> str:
        try:
            return str(self.docs[idx].doc_id)
        except Exception:
            return ""

    def list_regions_for_antalya(self) -> List[Tuple[str, int]]:
        counts = {rn: len(ids) for rn, ids in self.region_index.items()}
        preferred = [
            "muratpasa", "lara", "kundu", "konyaalti", "kepez", "aksu",
            "kemer", "belek", "serik",
            "side", "manavgat", "alanya",
            "kas", "kalkan",
            "cirali", "olympos",
            "kumluca", "finike", "demre",
            "antalya",
        ]
        out: List[Tuple[str, int]] = []
        used = set()
        for rn in preferred:
            if rn in counts and rn not in used and counts[rn] > 0:
                used.add(rn)
                out.append((pretty_region_name(rn), counts[rn]))
        remaining = [(pretty_region_name(rn), ct) for rn, ct in counts.items() if rn not in used]
        remaining.sort(key=lambda x: x[1], reverse=True)
        remaining = [x for x in remaining if x[1] >= 2]
        out.extend(remaining[:12])
        return out

    def fuzzy_region(self, q_norm: str) -> Optional[str]:
        if not self.region_norms or len(q_norm) < 3:
            return None
        qn = canonical_region_norm(q_norm)
        if qn in self.region_norms:
            return qn
        best = ("", 0.0)
        for rn in self.region_norms:
            sc = similarity(qn, rn)
            if sc > best[1]:
                best = (rn, sc)
        return best[0] if best[1] >= 0.60 else None

    def region_from_query(self, qn: str) -> Optional[str]:
        qn2 = canonical_region_norm(qn)
        if qn2 in self.region_norms:
            return qn2
        m = re.search(r"\b([a-z0-9]{3,})\s*(da|de|ta|te)\b", qn2)
        if m:
            cand = canonical_region_norm(m.group(1))
            if cand in self.region_norms:
                return cand
        for t in qn2.split():
            cand = canonical_region_norm(t)
            if cand in self.region_norms:
                return cand
        return None

    def hotels_in_region(self, region_norm: str, sort_pref: str) -> List[int]:
        ids = self.region_index.get(region_norm, [])[:]
        if sort_pref == "reviews":
            ids.sort(key=lambda i: (self.docs[i].review_count or 0, self.docs[i].rating or 0.0), reverse=True)
        else:
            ids.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)
        return ids

    def apply_filters(
        self,
        ids: List[int],
        amenity_keys: List[str],
        require_family: bool,
        min_rating: Optional[float],
        min_reviews: Optional[int],
    ) -> List[int]:
        if not amenity_keys and not require_family and min_rating is None and min_reviews is None:
            return ids

        out: List[int] = []
        for idx in ids:
            h = self.docs[idx]
            if min_rating is not None and (h.rating is None or h.rating < min_rating):
                continue
            if min_reviews is not None and (h.review_count is None or h.review_count < min_reviews):
                continue

            ok = True
            for k in amenity_keys:
                if amenity_exists(h, k, structured_only=False) is not True:
                    ok = False
                    break
            if not ok:
                continue

            if require_family:
                if is_family_friendly(h) is not True:
                    continue

            out.append(idx)

        return out

    def fmt_list_page_with_ids(self, ids: List[int], offset: int, k: int) -> Tuple[str, bool, List[str]]:
        page = ids[offset: offset + k]
        if not page:
            return "Bu bölgede gösterecek başka otel kalmadı.", False, []
        lines = []
        docids: List[str] = []
        for global_no, idx in enumerate(page, start=offset + 1):
            h = self.docs[idx]
            rating_txt = fmt_rating(h.rating, h.review_count)
            rank = f" | Sıralama: {h.ranking}" if h.ranking else ""
            lines.append(f"{global_no}. {h.name} — {pretty_region_name(canonical_region_norm(h.region))} — {rating_txt}{rank}")
            did = self._docid(idx)
            if did:
                docids.append(did)
        return "\n".join(lines), True, docids

    def fmt_list_page(self, ids: List[int], offset: int, k: int) -> Tuple[str, bool]:
        txt, ok, _ = self.fmt_list_page_with_ids(ids, offset, k)
        return txt, ok

    def find_hotel_by_name_strict(self, q: str) -> Optional[int]:
        qn = clean_for_name_match(q)
        if len(qn) < 3:
            return None
        toks = qn.split()
        hits: List[int] = []
        for idx, nn in self.name_index:
            if all(t in nn for t in toks):
                hits.append(idx)
        if not hits:
            return None
        hits = list(dict.fromkeys(hits))
        hits.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)
        return hits[0]

    def find_hotel_by_name_soft(self, q: str) -> Optional[int]:
        qn = clean_for_name_match(q)
        if len(qn) < 3:
            return None
        best = (-1.0, None)
        for idx, nn in self.name_index:
            sc = similarity(qn, nn)
            if sc > best[0]:
                best = (sc, idx)
        if best[0] >= 0.62:
            return best[1]
        return None

    def show_hotel_detail(self, idx: int, extra: bool = False, show_all_amenities: bool = False) -> str:
        h = self.docs[idx]
        lines = [
            f"🏨 **{h.name}**",
            f"📍 Bölge: {pretty_region_name(canonical_region_norm(h.region))}",
            f"⭐ {fmt_rating(h.rating, h.review_count)}",
        ]
        if h.ranking:
            lines.append(f"🏆 Sıralama: {h.ranking}")
        if h.address:
            lines.append(f"🧭 Adres: {h.address}")
        if h.price_level:
            lines.append(f"💸 Fiyat seviyesi: {h.price_level}")
        if h.price:
            lines.append(f"💰 Fiyat: {h.price}")

        am_limit = 80 if show_all_amenities else (26 if extra else 12)
        am_tr = translate_list(h.amenities, limit=am_limit)
        if am_tr:
            lines.append("✨ Olanaklar: " + ", ".join(am_tr))
            if (not show_all_amenities) and len(h.amenities) > am_limit:
                lines.append("🧾 Not: Daha fazlası için “tüm olanaklar” yazabilirsin.")

        fam = is_family_friendly(h)
        if fam is True:
            lines.append("👨‍👩‍👧‍👦 Aile için uygunluk: Veriye göre **aile/çocuk dostu** görünüyor.")
        else:
            lines.append("👨‍👩‍👧‍👦 Aile için uygunluk: Bu bilgi veride mevcut değil.")

        if extra:
            txt = (h.raw_text or "").strip()
            if txt:
                short = re.sub(r"\s+", " ", txt)
                short = short[:520] + ("..." if len(short) > 520 else "")
                lines.append(f"📝 Ek bilgi (KB metninden): {short}")
            samples = extract_review_samples(h, k=2)
            if samples:
                lines.append("🗣️ Örnek yorumlar:")
                lines.extend(samples)

        if h.phone:
            lines.append(f"☎️ Telefon: {h.phone}")
        if h.url:
            lines.append(f"🔗 Link: {h.url}")

        lines.append("🗣️ İpucu: “yorumları göster”, “havuz var mı”, “spa var mı”, “denize sıfır mı”, “tüm olanaklar”, “daha fazla detay”")
        return "\n".join(lines)

    def compare_hotels(self, idx1: int, idx2: int) -> str:
        a = self.docs[idx1]
        b = self.docs[idx2]

        def brief(h):
            return {
                "Bölge": pretty_region_name(canonical_region_norm(h.region)),
                "Puan": (f"{h.rating:.1f}/5.0" if h.rating is not None else "—"),
                "Yorum": (str(h.review_count) if h.review_count is not None else "—"),
                "Sıralama": (h.ranking if h.ranking else "—"),
                "Fiyat seviyesi": (h.price_level if h.price_level else "—"),
            }

        A = brief(a)
        B = brief(b)

        keys = ["havuz", "denize_sifir", "spa", "wifi", "otopark", "fitness", "kids"]

        def amen(h, k):
            v = amenity_exists(h, k, structured_only=False)
            if v is True:
                return "✅"
            return "—"

        lines = []
        lines.append(f"🔁 **Karşılaştırma**: {a.name}  vs  {b.name}")
        lines.append("")
        lines.append("**Özet**")
        lines.append(f"- Bölge: {A['Bölge']}  |  {B['Bölge']}")
        lines.append(f"- Puan: {A['Puan']} (Yorum: {A['Yorum']})  |  {B['Puan']} (Yorum: {B['Yorum']})")
        lines.append(f"- Sıralama: {A['Sıralama']}  |  {B['Sıralama']}")
        lines.append(f"- Fiyat seviyesi: {A['Fiyat seviyesi']}  |  {B['Fiyat seviyesi']}")
        lines.append("")
        lines.append("**Olanaklar (veride varsa)**")
        for k in keys:
            lines.append(f"- {human_key_tr(k)}: {amen(a, k)}  |  {amen(b, k)}")
        lines.append("")
        a_score = score_for_sort(a)
        b_score = score_for_sort(b)
        if a_score > b_score:
            lines.append(f"✅ **Veriye göre öne çıkan**: {a.name} (puan/yorum dengesi daha iyi görünüyor).")
        elif b_score > a_score:
            lines.append(f"✅ **Veriye göre öne çıkan**: {b.name} (puan/yorum dengesi daha iyi görünüyor).")
        else:
            lines.append("✅ **Veriye göre** ikisi de çok yakın görünüyor.")
        lines.append("İstersen “1 numarayı detay göster” gibi tek tek detay da açabilirim.")
        return "\n".join(lines)

    # ------------------------------------------------------------
    # Core answering (optionally returning retrieved doc_ids)
    # ------------------------------------------------------------
    def answer(self, raw: str, st: SessionState) -> str:
        text, _ = self._answer(raw, st, with_retrieval=False)
        return text

    def answer_with_retrieval(self, raw: str, st: SessionState) -> Dict[str, Any]:
        text, docids = self._answer(raw, st, with_retrieval=True)
        return {"answer": text, "retrieved_doc_ids": docids}

    def _answer(self, raw: str, st: SessionState, with_retrieval: bool = False) -> Tuple[str, List[str]]:
        raw = raw.strip()
        qn = normalize_text(raw)
        raw_num = normalize_raw_for_numbers(raw)

        def RET(txt: str, docids: Optional[List[str]] = None) -> Tuple[str, List[str]]:
            return txt, (docids or []) if with_retrieval else []

        if contains_greeting(qn):
            return RET("Merhaba! 🙂 Antalya’da hangi ilçe/bölgede otel arıyorsun? (Örn: “Kemer”, “Belek”, “Lara”, “Manavgat”, “Side”)")

        # ----------------------------------------------------------------
        # Compare
        # ----------------------------------------------------------------
        if is_compare_intent(qn):
            if ("bu ikisini" in qn or "bu iki" in qn) and len(st.last_list_ids) >= 2:
                a = st.last_list_ids[0]
                b = st.last_list_ids[1]
                return RET(self.compare_hotels(a, b), [self._docid(a), self._docid(b)])

            pair = parse_two_numbers_for_compare(qn)
            if pair and st.last_list_ids:
                a_no, b_no = pair
                if 1 <= a_no <= len(st.last_list_ids) and 1 <= b_no <= len(st.last_list_ids):
                    a = st.last_list_ids[a_no - 1]
                    b = st.last_list_ids[b_no - 1]
                    return RET(self.compare_hotels(a, b), [self._docid(a), self._docid(b)])

            names = split_two_names(raw)
            if names:
                i1 = self.find_hotel_by_name_strict(names[0]) or self.find_hotel_by_name_soft(names[0])
                i2 = self.find_hotel_by_name_strict(names[1]) or self.find_hotel_by_name_soft(names[1])
                if i1 is not None and i2 is not None:
                    return RET(self.compare_hotels(i1, i2), [self._docid(i1), self._docid(i2)])

            if len(st.last_list_ids) == 2:
                a = st.last_list_ids[0]
                b = st.last_list_ids[1]
                return RET(self.compare_hotels(a, b), [self._docid(a), self._docid(b)])

            return RET("Kıyas için iki otel söyle 🙂 Örn: “Maxx Royal Belek ve Voyage Belek kıyasla” veya “1 ve 2’yi kıyasla”")

        # ----------------------------------------------------------------
        # More detail
        # ----------------------------------------------------------------
        if is_more_detail_cmd(qn):
            if st.last_hotel_idx is None:
                return RET("Detay için önce bir otel seç 🙂 (listeden numara yazabilir veya otel adını yazabilirsin).")
            idx = st.last_hotel_idx
            return RET(self.show_hotel_detail(idx, extra=True), [self._docid(idx)])

        # ----------------------------------------------------------------
        # "Antalya" -> region list
        # ----------------------------------------------------------------
        if qn == "antalya":
            st.pending_province_norm = "antalya"
            regs = self.list_regions_for_antalya()
            if regs:
                formatted = ", ".join([f"{name} ({ct})" for name, ct in regs])
                return RET(
                    "Antalya için hangi ilçe/bölgede otel arıyorsun? (parantez içi: otel sayısı)\n"
                    f"Seçenekler: {formatted}\n"
                    "Örn: “Lara 4.6+ puan 500+ yorum otel öner”"
                )
            return RET("Antalya için bölgeleri çıkaramadım. Bu bilgi veride mevcut değil.")

        # ----------------------------------------------------------------
        # Clear filters
        # ----------------------------------------------------------------
        if is_filter_clear_cmd(qn):
            if st.last_base_list_ids:
                st.last_list_ids = st.last_base_list_ids[:]
                st.last_offset = 0
                st.last_filters_desc = ""
                page_text, _, docids = self.fmt_list_page_with_ids(st.last_list_ids, 0, st.last_page_size)
                return RET("Filtreleri kaldırdım ✅\n\n" + page_text, docids)
            return RET("Kaldırılacak filtre yok.")

        # ----------------------------------------------------------------
        # "daha fazla" / "baska" pagination
        # ----------------------------------------------------------------
        if (is_more_cmd(qn) or is_another_cmd(qn)) and (not is_more_detail_cmd(qn)):
            if not st.last_list_ids:
                return RET("Önce bir ilçe/bölge seçelim 🙂 (Örn: “Antalya” sonra “Kemer”)")
            st.last_offset += st.last_page_size
            page_text, has_any, docids = self.fmt_list_page_with_ids(st.last_list_ids, st.last_offset, st.last_page_size)
            if not has_any:
                return RET(page_text, [])
            return RET(page_text + "\n\nİpucu: Detay için numara yaz (örn: 7).", docids)

        # ----------------------------------------------------------------
        # "top N"
        # ----------------------------------------------------------------
        topn = parse_top_n(qn)
        if topn is not None and st.last_list_ids and self.region_from_query(qn) is None:
            st.last_page_size = max(1, min(30, topn))
            st.last_offset = 0
            page_text, _, docids = self.fmt_list_page_with_ids(st.last_list_ids, 0, st.last_page_size)
            return RET(f"Top {st.last_page_size} güncellendi ✅\n\n" + page_text, docids)

        # ----------------------------------------------------------------
        # all list
        # ----------------------------------------------------------------
        if is_all_list_cmd(qn):
            if not st.last_list_ids:
                return RET("Önce bir ilçe/bölge seç 🙂")
            total = len(st.last_list_ids)
            cap = 120
            page_text, _, docids = self.fmt_list_page_with_ids(st.last_list_ids, 0, min(total, cap))
            if total <= cap:
                return RET(page_text, docids)
            return RET(page_text + f"\n\n(Not: İlk {cap} oteli gösterdim. Kalan {total - cap} için “daha fazla”.)", docids)

        # ----------------------------------------------------------------
        # all amenities
        # ----------------------------------------------------------------
        if wants_all_amenities(qn):
            if st.last_hotel_idx is None:
                return RET("Tüm olanaklar için önce bir otel seç 🙂 (numara ya da otel adı)")
            idx = st.last_hotel_idx
            return RET(self.show_hotel_detail(idx, show_all_amenities=True), [self._docid(idx)])

        # ----------------------------------------------------------------
        # number selection
        # ----------------------------------------------------------------
        sel = is_number_selection(raw)
        if sel is not None and st.last_list_ids:
            if 1 <= sel <= len(st.last_list_ids):
                idx = st.last_list_ids[sel - 1]
                st.last_hotel_idx = idx
                return RET(self.show_hotel_detail(idx), [self._docid(idx)])
            return RET(f"Geçerli aralık: 1 - {len(st.last_list_ids)}")

        # ----------------------------------------------------------------
        # Amenity / numeric filters
        # ----------------------------------------------------------------
        amenity_keys = extract_amenity_keys_multi(qn)
        min_rating = parse_min_rating(raw_num)
        min_reviews = parse_min_reviews(raw_num)

        region_norm = self.region_from_query(qn)
        if st.pending_province_norm == "antalya" and region_norm is None:
            region_norm = self.fuzzy_region(qn)

        list_intent = is_list_filter_intent(qn)
        require_family_filter = (("aile" in qn or "cocuk" in qn or "çocuk" in qn or "kids" in qn) and list_intent)
        sort_pref = parse_sort_pref(qn)

        # bare filter: if user says only "denize sıfır" after a list
        if (not list_intent) and st.last_base_list_ids and (region_norm is None) and (not has_var_mi(qn)) and (not has_detail_intent(qn)):
            if amenity_keys or (min_rating is not None) or (min_reviews is not None):
                list_intent = True
                require_family_filter = ("aile" in qn or "cocuk" in qn or "çocuk" in qn or "kids" in qn)

        # ----------------------------------------------------------------
        # Review text intent
        # ----------------------------------------------------------------
        if has_reviews_text_intent(qn):
            idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw) or st.last_hotel_idx
            if idx is None:
                return RET("Hangi otelin yorumlarını istiyorsun? (otel adı yaz veya listeden numara)")
            st.last_hotel_idx = idx
            h = self.docs[idx]
            samples = extract_review_samples(h, k=3)
            if not samples:
                return RET("Bu bilgi veride mevcut değil.", [self._docid(idx)])
            return RET(f"📝 **{h.name}** için örnek yorumlar:\n" + "\n".join(samples), [self._docid(idx)])

        # ----------------------------------------------------------------
        # Amenity yes/no (structured_only=True)
        # ----------------------------------------------------------------
        if has_var_mi(qn) and amenity_keys:
            idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw) or st.last_hotel_idx
            if idx is None:
                return RET("Hangi otel için soruyorsun? (otel adı yaz veya numara seç)")
            st.last_hotel_idx = idx
            h = self.docs[idx]
            lines = []
            for k in amenity_keys:
                ok = amenity_exists(h, k, structured_only=True)
                label = human_key_tr(k)
                if ok is True:
                    if k == "denize_sifir":
                        lines.append(f"Evet ✅ **{h.name}** oteli **denize sıfır** konumda.")
                    else:
                        lines.append(f"Evet ✅ **{h.name}** otelinde **{label}** var.")
                else:
                    lines.append("Bu bilgi veride mevcut değil.")
            return RET("\n".join(lines), [self._docid(idx)])

        # ----------------------------------------------------------------
        # Family (single hotel)
        # ----------------------------------------------------------------
        if asks_family(qn) and looks_like_family_question(qn) and (not list_intent):
            idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw) or st.last_hotel_idx
            if idx is None:
                return RET("Hangi otel için soruyorsun? (otel adını yaz veya listeden numara seç)")
            st.last_hotel_idx = idx
            h = self.docs[idx]
            fam = is_family_friendly(h)
            if fam is True:
                return RET(f"Evet — veriye göre **{h.name}** aile/çocuk dostu görünüyor.", [self._docid(idx)])
            return RET("Bu bilgi veride mevcut değil.", [self._docid(idx)])

        # ----------------------------------------------------------------
        # v10_2: Single-fact direct answers (puan / yorum sayısı)
        # ----------------------------------------------------------------
        if has_detail_intent(qn) and (wants_rating_fact(qn) or wants_review_count_fact(qn)) and (region_norm is None) and (not list_intent):
            idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw) or st.last_hotel_idx
            if idx is not None:
                h = self.docs[idx]
                st.last_hotel_idx = idx
                if wants_review_count_fact(qn) and not wants_rating_fact(qn):
                    if h.review_count is None:
                        return RET("Bu bilgi veride mevcut değil.", [self._docid(idx)])
                    rc = int(h.review_count)
                    return RET(f"{h.name} — Yorum/Değerlendirme: {rc} ({rc} değerlendirme)", [self._docid(idx)])
                # rating
                if h.rating is None:
                    return RET("Bu bilgi veride mevcut değil.", [self._docid(idx)])
                if h.review_count is not None:
                    return RET(f"{h.name} — Puan: {h.rating:.1f}/5.0 ({int(h.review_count)} değerlendirme)", [self._docid(idx)])
                return RET(f"{h.name} — Puan: {h.rating:.1f}/5.0", [self._docid(idx)])

        # ----------------------------------------------------------------
        # Filter on existing base list (no new region)
        # ----------------------------------------------------------------
        if st.last_base_list_ids and list_intent and (min_rating is not None or min_reviews is not None or amenity_keys or require_family_filter) and region_norm is None:
            filtered = self.apply_filters(st.last_base_list_ids, amenity_keys, require_family_filter, min_rating, min_reviews)
            st.last_list_ids = filtered
            st.last_offset = 0

            desc_parts = []
            if amenity_keys:
                desc_parts.extend([human_key_tr(k) for k in amenity_keys])
            if require_family_filter:
                desc_parts.append("aile/çocuk dostu")
            if min_rating is not None:
                desc_parts.append(f"puan ≥ {min_rating:.1f}")
            if min_reviews is not None:
                desc_parts.append(f"yorum ≥ {min_reviews}")
            st.last_filters_desc = " + ".join(desc_parts)

            if not filtered:
                return RET(f"Bu filtrelerle eşleşen otel yok. (Filtre: {st.last_filters_desc})\nİstersen “filtreleri kaldır” yaz.", [])
            page_text, _, docids = self.fmt_list_page_with_ids(filtered, 0, st.last_page_size)
            return RET(
                f"Filtrelenmiş liste (Filtre: {st.last_filters_desc}) — ilk {st.last_page_size}:\n"
                f"{page_text}\n\n"
                "İpucu: “daha fazla” veya numara (örn: 3).",
                docids
            )

        # ----------------------------------------------------------------
        # Recommend / region selection
        # ----------------------------------------------------------------
        if is_reco_cmd(qn) or region_norm is not None:
            if region_norm is None:
                return RET("Hangi ilçe/bölge? (Kemer/Belek/Lara/Manavgat/Side)")
            st.pending_province_norm = None
            st.last_region = region_norm
            st.last_sort_pref = sort_pref

            base_ids = self.hotels_in_region(region_norm, sort_pref=sort_pref)
            if not base_ids:
                return RET("Bu bölgede otel bulamadım.", [])

            st.last_base_list_ids = base_ids

            filtered_ids = self.apply_filters(base_ids, amenity_keys, require_family_filter, min_rating, min_reviews) if list_intent else base_ids
            st.last_list_ids = filtered_ids
            st.last_offset = 0

            desc_parts = []
            if list_intent:
                if amenity_keys:
                    desc_parts.extend([human_key_tr(k) for k in amenity_keys])
                if require_family_filter:
                    desc_parts.append("aile/çocuk dostu")
                if min_rating is not None:
                    desc_parts.append(f"puan ≥ {min_rating:.1f}")
                if min_reviews is not None:
                    desc_parts.append(f"yorum ≥ {min_reviews}")
            st.last_filters_desc = " + ".join(desc_parts)

            region_disp = pretty_region_name(region_norm)
            page_text, _, docids = self.fmt_list_page_with_ids(st.last_list_ids, 0, st.last_page_size)

            if st.last_filters_desc:
                return RET(
                    f"{region_disp} için öneriler (Filtre: {st.last_filters_desc}) — ilk {st.last_page_size}:\n"
                    f"{page_text}\n\n"
                    "İpucu: “daha fazla” / numara (örn: 3).",
                    docids
                )
            return RET(
                f"{region_disp} için öneriler (ilk {st.last_page_size}):\n"
                f"{page_text}\n\n"
                "İpucu: “daha fazla” / numara (örn: 3).",
                docids
            )

        # ----------------------------------------------------------------
        # General detail intent
        # ----------------------------------------------------------------
        if has_detail_intent(qn):
            idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw) or st.last_hotel_idx
            if idx is None:
                return RET("Hangi otel hakkında bilgi istiyorsun? (otel adı veya numara)")
            st.last_hotel_idx = idx
            return RET(self.show_hotel_detail(idx), [self._docid(idx)])

        # ----------------------------------------------------------------
        # Direct name mention
        # ----------------------------------------------------------------
        idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw)
        if idx is not None:
            st.last_hotel_idx = idx
            return RET(self.show_hotel_detail(idx), [self._docid(idx)])

        return RET("Anladım 🙂 “Antalya” yazıp ilçe seçebilir veya direkt “Kemer / Belek / Lara / Side” yazabilirsin.")


# ============================================================
# Auto tests
# ============================================================
AUTO_TEST_SETS: Dict[str, List[str]] = {
    "5": ["antalya", "side", "top 10", "denize sıfır"],
    "7": ["antalya", "belek", "en az 10000 yorum olsun", "bu ikisini kıyasla"],
    "8": ["antalya", "kemer", "denize sıfır havuzlu otel öner en az 1000 yorum olsun", "7", "aileyle gitmek için uygun mu"],
    "9": ["antalya", "kemer", "puanı 4.6+ olanları göster", "filtreleri kaldır"],
}


def run_auto_test(chat: PreparedHotelChat, page_size: int, which: str) -> None:
    keys = list(AUTO_TEST_SETS.keys()) if which == "all" else [which]
    for k in keys:
        if k not in AUTO_TEST_SETS:
            continue
        print("\n" + "=" * 80)
        print(f"AUTO TEST SET {k}")
        print("=" * 80)
        st = SessionState(last_page_size=page_size)
        for q in AUTO_TEST_SETS[k]:
            print(f"\n🔍 Soru: {q}")
            print("💬 Cevap:")
            print(chat.answer(q, st))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--kb-file", default="hotel_kb_v2.jsonl")
    ap.add_argument("--page-size", type=int, default=5)
    ap.add_argument("--auto-test", default="", help="5/7/8/9/all")
    args = ap.parse_args()

    kb_path = os.path.join(args.prepared_dir, args.kb_file)
    if not os.path.exists(kb_path):
        raise FileNotFoundError(f"KB bulunamadı: {kb_path}")

    docs = load_kb_jsonl(kb_path)
    chat = PreparedHotelChat(docs)

    print("=" * 80)
    print("RAG CHAT TEST (prepared KB v10.2 - eval retrieval ids + single_fact formatting)")
    print("=" * 80)
    print(f"[INFO] kb={kb_path} loaded_docs={len(docs)} regions={len(chat.region_norms)}")
    print("İpucu: “Antalya” → ilçe/bölge → numara → “yorumları göster / havuz var mı / tüm olanaklar / daha fazla detay”")
    print("Auto test: --auto-test 7/8/9 veya --auto-test all")
    print("=" * 80)

    if args.auto_test:
        run_auto_test(chat, args.page_size, args.auto_test)
        return

    st = SessionState(last_page_size=args.page_size)
    print("İnteraktif mod: 'quit' / 'çık' ile çık")

    while True:
        user_q = input("\n🔍 Sorunuz: ").strip()
        if not user_q:
            continue
        if user_q.lower() in {"quit", "çık", "cik", "exit"}:
            break
        print("\n💬 CEVAP:")
        print(chat.answer(user_q, st))


if __name__ == "__main__":
    main()
