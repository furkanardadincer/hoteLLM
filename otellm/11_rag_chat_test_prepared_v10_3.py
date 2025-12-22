# 11_rag_chat_test_prepared_v10_3.py
# -*- coding: utf-8 -*-
"""
Prepared KB (jsonl) üstünden kural-tabanlı RAG/chat.

v10_3 değişiklikleri (senin istediğin patch'ler entegre):
- PATCH 1: single_fact sorularında (puan/yorum sayısı vs) önce OTELİ bul -> bölgeyi ignore et
- PATCH 2: list_filter'da min_reviews varsa sort_pref='reviews'
- PATCH 3: region_index az sonuç verirse fallback scan ile address/ranking/raw_text içinde bölge kelimesi ara
- Ek: list_filter için retrieved_doc_ids state'e yazılır (evaluate tarafında retrieval metrikleri çalışsın diye)

Not:
- evaluate_v1.py, bu dosyayı `load_kb_jsonl` ve `PreparedHotelChat` ile import ediyor.
- Bu dosya hem interaktif çalışır, hem evaluate senaryosuna uygundur.
"""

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
    "Kemeragzi", "Guzeloba", "Kundu", "Lara", "Konyaaltı", "Muratpaşa", "Muratpasa", "Kepez", "Aksu",
    "Belek", "Serik",
    "Kemer",
    "Side", "Manavgat",
    "Alanya",
    "Kaş", "Kas", "Kalkan",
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

# Ranking'den gelen yer adı bazı bölgelerde daha güvenilir (kundu/kemer/belek vs)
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

    doc_id = str(
        obj.get("location_id")
        or obj.get("id")
        or meta.get("location_id")
        or meta.get("id")
        or obj.get("doc_id")
        or fallback_id
    )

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


# ✅ v10_3: "mi" her yerde var diye false-positive olmasın (var mı / mevcut mu)
def has_var_mi(qn: str) -> bool:
    return bool(re.search(r"\b(var\s+mi|mevcut\s+mu|mevcut\s+mi)\b", qn))


def has_detail_intent(qn: str) -> bool:
    return bool(re.search(
        r"\b(detay\w*|hakkinda|bilgi|adres\w*|telefon\w*|web|url|siralama\w*|olanak\w*|imkan\w*|fiyat\w*|price|puan\w*|rating|yorum\w*|degerlendirm\w*|değerlendirm\w*)\b",
        qn
    ))


def wants_all_amenities(qn: str) -> bool:
    return bool(re.search(r"\b(tum\s+olanak\w*|tüm\s+olanak\w*|olanaklarin\s+tamam\w*|tum\s+imkan\w*|tüm\s+imkan\w*)\b", qn))


def has_reviews_text_intent(qn: str) -> bool:
    if "review" in qn:
        return True
    if "yorum" not in qn and "degerlendirme" not in qn and "değerlendirme" not in qn:
        return False
    return bool(re.search(r"\b(yorumlar\w*\s+(goster|göster|oku|incele)|yorumlar\w*\s+nasil|yorumlar\w*\s+nasıl|yorumlar\w*\s+ne\s+diyor|yorumlar\w*\s+ver|yorumlar\w*\s+paylas)\b", qn))


def wants_rating_fact(qn: str) -> bool:
    return bool(re.search(r"\b(puan\w*|rating)\b", qn))


def wants_review_count_fact(qn: str) -> bool:
    return bool(re.search(r"\b(yorum\s+say\w*|kac\s+degerlendirme|kaç\s+değerlendirme|degerlendirme\s+say\w*|değerlendirme\s+say\w*|review\s+count)\b", qn))


def asks_family(qn: str) -> bool:
    has_family_word = bool(re.search(r"\b(aile\w*|cocuk\w*|kids)\b", qn))
    has_judgement = bool(re.search(r"\b(uygun|dostu|friendly)\b", qn))
    return has_family_word and has_judgement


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
    # "en az 500 yorum" gibi
    if re.search(r"\ben\s+az\s+\d+\s+(yorum|degerlendirme|değerlendirme)\b", qn):
        return True
    return False


STOPWORDS_NAME = {
    "otel", "oteli", "otelde", "oteller", "oner", "oneri", "tavsiye", "goster", "gosterir",
    "daha", "fazla", "baska", "bir", "tane", "yorum", "yorumlar", "yorumlarini", "yorumlarını",
    "havuz", "wifi", "spa", "denize", "sifir", "sıfır", "aile", "cocuk", "çocuk",
    "puan", "puani", "puanı", "degerlendirme", "değerlendirme", "fiyat", "var", "mi", "mu", "mü", "mevcut",
    "kiyasla", "karsilastir", "kaç", "kac", "nedir", "ne", "sahip",
    "otelinin", "otelinde", "otelin",
    "bolgesinde", "bölgesinde", "bolge", "bölge", "ilcesinde", "ilçesinde",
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
def fmt_rating(r: Optional[float], rc: Optional[int]) -> str:
    if r is None:
        return "Puan: Bu bilgi veride mevcut değil."
    if rc is not None:
        return f"Puan: {r:.1f}/5.0 ({rc} değerlendirme)"
    return f"Puan: {r:.1f}/5.0"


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


def amenity_exists(h: HotelDoc, key: str, structured_only: bool = False) -> Optional[bool]:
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


def is_family_friendly(h: HotelDoc) -> Optional[bool]:
    tags_norm = {normalize_text(t.replace("_", " ")) for t in h.tags}
    am_norm = {normalize_text(a) for a in h.amenities}
    yes_signals = {"kids friendly", "family friendly", "kids club", "kids activities", "family rooms", "babysitting"}
    if any(s in tags_norm for s in yes_signals):
        return True
    if any(("kids" in x) or ("family" in x) or ("babysit" in x) for x in am_norm):
        return True
    return None


def extract_review_samples(h: HotelDoc, k: int = 3) -> List[str]:
    out: List[str] = []
    if not h.reviews:
        return out
    for r in h.reviews[: max(0, k)]:
        if not isinstance(r, dict):
            continue
        txt = (r.get("text") or r.get("content") or r.get("review") or "").strip()
        if txt:
            txt = re.sub(r"\s+", " ", txt)
            out.append(txt[:240])
    return out


# ============================================================
# Session / State
# ============================================================
@dataclass
class SessionState:
    last_hotel_idx: Optional[int] = None
    last_results: List[int] = field(default_factory=list)  # last list of indices
    last_offset: int = 0
    last_page_size: int = 5
    last_region: Optional[str] = None
    active_filters: Dict[str, Any] = field(default_factory=dict)
    last_retrieved_doc_ids: List[str] = field(default_factory=list)  # evaluation için


# ============================================================
# Chat engine
# ============================================================
class PreparedHotelChat:
    def __init__(self, docs: List[HotelDoc]):
        self.docs = docs
        self.name_index: Dict[str, List[int]] = {}
        self.region_index: Dict[str, List[int]] = {}
        self._build_indexes()

    # ---------- indexing ----------
    def _build_indexes(self):
        for i, d in enumerate(self.docs):
            key = normalize_text(d.name)
            if key:
                self.name_index.setdefault(key, []).append(i)

            r = canonical_region_norm(d.region or d.city or "")
            if not r:
                r = "antalya"
            self.region_index.setdefault(r, []).append(i)

        # region list'lerini sort'lamıyoruz; list_filter sırasında sort yapılacak

    def _docid(self, idx: int) -> str:
        try:
            return str(self.docs[idx].doc_id)
        except Exception:
            return str(idx)

    # ---------- name matching ----------
    def find_hotel_by_name_strict(self, raw: str) -> Optional[int]:
        key = normalize_text(raw)
        if key in self.name_index and self.name_index[key]:
            return self.name_index[key][0]
        return None

    def find_hotel_by_name_soft(self, raw: str) -> Optional[int]:
        cleaned = clean_for_name_match(raw)
        if not cleaned:
            return None
        # hızlı tarama: en iyi similarity
        best_i = None
        best_s = 0.0
        for i, d in enumerate(self.docs):
            nm = normalize_text(d.name)
            if not nm:
                continue
            # küçük optimizasyon: cleaned içindeki tokenlar isimde geçsin
            if cleaned and not any(t in nm for t in cleaned.split()[:2]):
                pass
            s = similarity(cleaned, nm)
            if s > best_s:
                best_s = s
                best_i = i
        if best_i is not None and best_s >= 0.62:
            return best_i
        return None

    # ---------- region resolving ----------
    def region_from_query(self, qn: str) -> Optional[str]:
        # bölge/ilçe kelimeleri query içinde bağımsız geçiyorsa yakala
        # (ama v10_3 PATCH 1 ile single_fact için region etkisini zaten bastırıyoruz)
        cands = region_candidates_from_text(qn)
        if not cands:
            return None
        return choose_primary_region(cands)

    # ---------- listing helpers ----------
    def hotels_in_region(self, region_norm: str, sort_pref: str) -> List[int]:
        ids = self.region_index.get(region_norm, [])[:]
        if sort_pref == "reviews":
            ids.sort(key=lambda i: (self.docs[i].review_count or 0, self.docs[i].rating or 0.0), reverse=True)
        else:
            ids.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)
        return ids

    # PATCH 3: fallback scan
    def hotels_in_region_fallback(self, region_norm: str, sort_pref: str) -> List[int]:
        base = self.region_index.get(region_norm, [])[:]

        if len(base) < 40:
            extra: List[int] = []
            pat = re.compile(rf"\b{re.escape(region_norm)}\b")
            for i, d in enumerate(self.docs):
                blob = normalize_text(" ".join([d.address or "", d.city or "", d.ranking or "", d.raw_text or ""]))
                if pat.search(blob):
                    extra.append(i)
            merged = list(dict.fromkeys(base + extra))
        else:
            merged = base

        if sort_pref == "reviews":
            merged.sort(key=lambda i: (self.docs[i].review_count or 0, self.docs[i].rating or 0.0), reverse=True)
        else:
            merged.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)

        return merged

    def apply_filters(
        self,
        base_ids: List[int],
        amenity_keys: List[str],
        min_rating: Optional[float],
        min_reviews: Optional[int],
        family_only: bool,
    ) -> List[int]:
        out: List[int] = []
        for i in base_ids:
            h = self.docs[i]
            if min_rating is not None:
                if h.rating is None or h.rating < min_rating:
                    continue
            if min_reviews is not None:
                if h.review_count is None or h.review_count < min_reviews:
                    continue
            if family_only:
                ff = is_family_friendly(h)
                if ff is not True:
                    continue
            ok = True
            for k in amenity_keys:
                ex = amenity_exists(h, k, structured_only=False)
                if ex is not True:
                    ok = False
                    break
            if not ok:
                continue
            out.append(i)
        return out

    # ---------- formatting ----------
    def format_hotel_brief(self, idx: int) -> str:
        h = self.docs[idx]
        region = pretty_region_name(canonical_region_norm(h.region or ""))
        parts = [f"{h.name}", f"Bölge: {region}"]
        parts.append(fmt_rating(h.rating, h.review_count))
        if h.ranking:
            parts.append(f"Sıralama: {h.ranking}")
        return "\n".join(parts)

    def format_hotel_detail(self, idx: int, all_amenities: bool = False) -> str:
        h = self.docs[idx]
        region = pretty_region_name(canonical_region_norm(h.region or ""))
        lines = [
            f"{h.name}",
            f"Bölge: {region}",
            fmt_rating(h.rating, h.review_count),
        ]
        if h.address:
            lines.append(f"Adres: {h.address}")
        if h.phone:
            lines.append(f"Telefon: {h.phone}")
        if h.url:
            lines.append(f"URL: {h.url}")
        if h.price:
            lines.append(f"Fiyat: {h.price}")
        if h.price_level:
            lines.append(f"Fiyat seviyesi: {h.price_level}")
        if h.amenities:
            lim = 50 if all_amenities else 10
            am = translate_list(h.amenities, lim)
            if am:
                lines.append(f"Olanaklar: {', '.join(am)}" + ("" if all_amenities or len(h.amenities) <= lim else " ..."))
        if h.tags:
            tags = translate_list(h.tags, 12)
            if tags:
                lines.append(f"Etiketler: {', '.join(tags)}")
        return "\n".join(lines)

    # ---------- answer ----------
    def answer(self, query: str, st: SessionState) -> str:
        raw = (query or "").strip()
        qn = normalize_text(raw)
        raw_num = normalize_raw_for_numbers(raw)

        def RET(text: str, retrieved_ids: Optional[List[str]] = None) -> str:
            st.last_retrieved_doc_ids = retrieved_ids or []
            return text

        # greetings
        if contains_greeting(qn):
            return RET("Merhaba! 🙂 Hangi şehir/ilçe ya da otel hakkında bilgi istersin?")

        # clear filters
        if is_filter_clear_cmd(qn):
            st.active_filters.clear()
            st.last_results = []
            st.last_offset = 0
            st.last_region = None
            return RET("Filtreleri temizledim. İstersen bir bölge (ör. Kemer/Belek/Lara/Side) veya otel adı yazabilirsin.")

        # number selection (from last list)
        sel = is_number_selection(raw)
        if sel is not None and st.last_results:
            idx_pos = sel - 1
            if 0 <= idx_pos < len(st.last_results):
                idx = st.last_results[idx_pos]
                st.last_hotel_idx = idx
                return RET(self.format_hotel_detail(idx, all_amenities=False), [self._docid(idx)])
            return RET("Bu numara listede yok. Listeden 1, 2, 3 ... yazabilirsin.")

        # more results pagination
        if is_more_cmd(qn) and st.last_results:
            st.last_offset += st.last_page_size
            return RET(self._render_list_page(st), [self._docid(i) for i in st.last_results[st.last_offset: st.last_offset + st.last_page_size]])

        # another
        if is_another_cmd(qn) and st.last_results:
            st.last_offset = 0
            # küçük shuffle yok; bir sonraki sayfayı göster
            st.last_offset = min(len(st.last_results), st.last_page_size)
            return RET(self._render_list_page(st), [self._docid(i) for i in st.last_results[: st.last_page_size]])

        # ============================================================
        # v10_3 PATCH 1: single_fact sorularında önce oteli bul, bölgeyi ignore et
        # ============================================================
        fact_intent = has_detail_intent(qn) and (wants_rating_fact(qn) or wants_review_count_fact(qn))
        if fact_intent:
            idx_guess = (
                self.find_hotel_by_name_strict(raw)
                or self.find_hotel_by_name_soft(raw)
                or st.last_hotel_idx
            )
            if idx_guess is not None:
                h = self.docs[idx_guess]
                st.last_hotel_idx = idx_guess

                # yalnız review_count sorusu
                if wants_review_count_fact(qn) and not wants_rating_fact(qn):
                    if h.review_count is None:
                        return RET("Bu bilgi veride mevcut değil.", [self._docid(idx_guess)])
                    return RET(f"{h.name} — Yorum/Değerlendirme: {int(h.review_count)}", [self._docid(idx_guess)])

                # rating sorusu (puan)
                if h.rating is None:
                    return RET("Bu bilgi veride mevcut değil.", [self._docid(idx_guess)])
                if h.review_count is not None:
                    return RET(
                        f"{h.name} — Puan: {h.rating:.1f}/5.0 ({int(h.review_count)} değerlendirme)",
                        [self._docid(idx_guess)]
                    )
                return RET(f"{h.name} — Puan: {h.rating:.1f}/5.0", [self._docid(idx_guess)])

        # region detect (for listing)
        region_norm = self.region_from_query(qn)
        if region_norm:
            st.last_region = region_norm

        # amenity yes/no intent
        amenity_keys = extract_amenity_keys_multi(qn)

        # family
        family_only = asks_family(qn)

        # numeric filters
        min_rating = parse_min_rating(raw_num)
        min_reviews = parse_min_reviews(raw_num)

        sort_pref = parse_sort_pref(qn)

        # ============================================================
        # v10_3 PATCH 2: min_reviews varsa sort='reviews'
        # ============================================================
        if min_reviews is not None:
            sort_pref = "reviews"

        top_n = parse_top_n(qn) or st.last_page_size

        # If query is about a specific hotel (detail) (not covered by PATCH 1: e.g. address/amenities)
        if has_detail_intent(qn) and not is_list_filter_intent(qn):
            idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw) or st.last_hotel_idx
            if idx is None:
                return RET("Hangi otelden bahsediyorsun? Otel adını yazabilir misin?")
            st.last_hotel_idx = idx
            all_amen = wants_all_amenities(qn)
            # reviews text request
            if has_reviews_text_intent(qn):
                samples = extract_review_samples(self.docs[idx], k=3)
                if not samples:
                    return RET("Bu bilgi veride mevcut değil.", [self._docid(idx)])
                txt = "\n\n".join([f"- {s}" for s in samples])
                return RET(f"{self.docs[idx].name} — Örnek yorumlar:\n{txt}", [self._docid(idx)])
            return RET(self.format_hotel_detail(idx, all_amenities=all_amen), [self._docid(idx)])

        # amenity yes/no (var mı?) — otel seçilmiş olmalı
        if amenity_keys and has_var_mi(qn) and not is_list_filter_intent(qn):
            idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw) or st.last_hotel_idx
            if idx is None:
                return RET("Hangi otel için soruyorsun? Otel adını yazabilir misin?")
            st.last_hotel_idx = idx
            h = self.docs[idx]
            # multi amenity: hepsi için durum yaz
            parts = []
            for k in amenity_keys:
                ex = amenity_exists(h, k, structured_only=False)
                if ex is True:
                    parts.append(f"{human_key_tr(k)}: Evet")
                else:
                    parts.append(f"{human_key_tr(k)}: Bu bilgi veride mevcut değil.")
            return RET(f"{h.name}\n" + "\n".join(parts), [self._docid(idx)])

        # list / filter intent
        if is_list_filter_intent(qn) or (region_norm is not None):
            if not region_norm and st.last_region:
                region_norm = st.last_region

            if not region_norm:
                return RET("Hangi bölge/ilçe için öneri istiyorsun? Örn: Kemer, Belek, Lara, Side, Alanya, Muratpaşa...")

            # PATCH 3: fallback region list
            base_ids = self.hotels_in_region_fallback(region_norm, sort_pref=sort_pref)

            # apply filters
            filtered = self.apply_filters(
                base_ids,
                amenity_keys=amenity_keys,
                min_rating=min_rating,
                min_reviews=min_reviews,
                family_only=family_only,
            )

            st.last_results = filtered
            st.last_offset = 0
            st.last_page_size = max(3, min(10, top_n))
            st.last_region = region_norm
            st.active_filters = {
                "amenities": amenity_keys,
                "min_rating": min_rating,
                "min_reviews": min_reviews,
                "family_only": family_only,
                "sort": sort_pref,
            }

            if not filtered:
                # filtreyi kullanıcıya özetle
                ftxt = []
                if amenity_keys:
                    ftxt.append(", ".join(human_key_tr(k) for k in amenity_keys))
                if min_rating is not None:
                    ftxt.append(f"min puan: {min_rating}")
                if min_reviews is not None:
                    ftxt.append(f"min yorum: {min_reviews}")
                if family_only:
                    ftxt.append("aile dostu")
                ft = (" (" + "; ".join(ftxt) + ")") if ftxt else ""
                return RET(f"{pretty_region_name(region_norm)} bölgesinde kriterlere uyan otel bulamadım{ft}.", [])

            # retrieved ids = first page ids (evaluate için)
            first_page = filtered[: st.last_page_size]
            return RET(self._render_list_page(st), [self._docid(i) for i in first_page])

        # fallback: try to interpret as hotel name
        idx = self.find_hotel_by_name_strict(raw) or self.find_hotel_by_name_soft(raw)
        if idx is not None:
            st.last_hotel_idx = idx
            return RET(self.format_hotel_brief(idx), [self._docid(idx)])

        return RET("Anladım 🙂 Bir bölge (ör. Kemer/Belek/Lara/Side/Alanya) ya da otel adı yazar mısın?")

    def _render_list_page(self, st: SessionState) -> str:
        region = pretty_region_name(st.last_region or "antalya")
        total = len(st.last_results)
        if total == 0:
            return f"{region} için sonuç yok."

        start = st.last_offset
        end = min(total, start + st.last_page_size)
        page = st.last_results[start:end]

        # filtre özeti
        f = st.active_filters or {}
        ftxt = []
        if f.get("amenities"):
            ftxt.append(" + ".join(human_key_tr(k) for k in f["amenities"]))
        if f.get("min_rating") is not None:
            ftxt.append(f"min puan {f['min_rating']}")
        if f.get("min_reviews") is not None:
            ftxt.append(f"min yorum {f['min_reviews']}")
        if f.get("family_only"):
            ftxt.append("aile dostu")
        if f.get("sort") == "reviews":
            ftxt.append("sırala: yorum")
        else:
            ftxt.append("sırala: puan")

        header = f"{region} için öneriler"
        if ftxt:
            header += " (" + "; ".join(ftxt) + ")"
        header += f"\nGösterilen: {start+1}-{end} / {total}\n"

        lines = [header]
        for j, idx in enumerate(page, start=1 + start):
            h = self.docs[idx]
            rr = fmt_rating(h.rating, h.review_count)
            lines.append(f"{j}. {h.name} — {rr}")

        if end < total:
            lines.append("\nDevamı için: 'daha fazla' yazabilirsin. Detay için listeden numara yaz (örn. 3).")

        return "\n".join(lines)


# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", required=True, help="prepared hotel_kb_v2.jsonl path")
    ap.add_argument("--page-size", type=int, default=5)
    args = ap.parse_args()

    docs = load_kb_jsonl(args.kb)
    chat = PreparedHotelChat(docs)
    st = SessionState(last_page_size=args.page_size)

    print("=" * 80)
    print("RAG CHAT TEST (prepared KB - v10_3)")
    print("=" * 80)
    print("İnteraktif mod: 'quit' / 'çık' ile çık")
    print("İpucu: Liste gördükten sonra 'daha fazla' yazabilirsin. Ayrıca listeden '3' yazarak otel seçebilirsin.")
    print("=" * 80)

    while True:
        try:
            q = input("\n🔍 Sorunuz: ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit", "cik", "çık"}:
            break
        ans = chat.answer(q, st)
        print("\n💬 CEVAP:\n" + ans)


if __name__ == "__main__":
    main()
