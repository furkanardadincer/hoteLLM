# 11_rag_chat_test_prepared_v6.py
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


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


# ============================================================
# TR translation for amenities (best-effort, no hallucination)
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
    "bar lounge area": "Bar/Lounge",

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
    "pet friendly": "Evcil hayvan dostu",
    "private balcony": "Özel balkon",
    "balcony": "Balkon",
}


def _norm_phrase(s: str) -> str:
    return normalize_text(s).replace("  ", " ").strip()


def to_turkish_phrase(s: str) -> str:
    raw = (s or "").strip()
    if not raw:
        return ""
    n = _norm_phrase(raw)
    n = n.replace("/", " ").replace("-", " ")
    n = re.sub(r"\s+", " ", n).strip()
    if n in PHRASE_TR:
        return PHRASE_TR[n]
    return raw  # unknown stays as-is (no hallucination)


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
# Region (district) system for Antalya (and subregions)
# - We treat regions as a "query grouping" even if city field differs.
# - We derive region from address + ranking + raw_text.
# ============================================================
REGION_HINTS = [
    # more specific first (so Lara doesn't get swallowed by Muratpaşa)
    "Kundu",
    "Lara",
    "Konyaaltı",
    "Muratpaşa",
    "Kepez",

    "Belek",
    "Serik",

    "Kemer",
    "Manavgat",
    "Side",
    "Alanya",

    "Kaş",
    "Kalkan",
    "Çıralı",
    "Cirali",
    "Olympos",
    "Olimpos",
    "Kumluca",
    "Finike",
    "Demre",
]


REGION_ALIASES = {
    "cirali": "çıralı",
    "cira li": "çıralı",
    "olympos": "olympos",
    "olimpos": "olympos",
    "side": "side",
    "manavgat": "manavgat",
    "belek": "belek",
    "kemer": "kemer",
    "alanya": "alanya",
    "muratpasa": "muratpasa",
    "konyaalti": "konyaalti",
    "lara": "lara",
    "kundu": "kundu",
    "kas": "kas",
    "kalkan": "kalkan",
    "serik": "serik",
}


def canonical_region_norm(x: str) -> str:
    xn = normalize_text(x)
    return REGION_ALIASES.get(xn, xn)


def pretty_region_name(region_norm: str) -> str:
    # display prettified Turkish
    mapping = {
        "cirali": "Çıralı",
        "çıralı": "Çıralı",
        "olympos": "Olympos",
        "olympos ": "Olympos",
        "olympos": "Olympos",
        "konyaalti": "Konyaaltı",
        "muratpasa": "Muratpaşa",
        "kas": "Kaş",
    }
    if region_norm in mapping:
        return mapping[region_norm]
    return region_norm.title()


def region_candidates_from_text(text: str) -> List[str]:
    if not text:
        return []
    tn = normalize_text(text)
    found: List[str] = []
    for h in REGION_HINTS:
        hn = canonical_region_norm(h)
        if re.search(rf"\b{re.escape(hn)}\b", tn):
            found.append(hn)
    # dedup keep order
    out, seen = [], set()
    for x in found:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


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
    regions: List[str] = field(default_factory=list)  # derived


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

    doc_id = str(obj.get("location_id") or obj.get("id") or meta.get("location_id") or meta.get("id") or obj.get("doc_id") or fallback_id)

    # derive regions: from address+ranking+raw_text+city
    region_text = " ".join([address or "", ranking or "", text or "", city or ""])
    regions = region_candidates_from_text(region_text)
    if not regions and city:
        regions = [canonical_region_norm(city)]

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
        regions=regions,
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
# Intents / Patterns (use normalized qn)
# ============================================================
def contains_greeting(qn: str) -> bool:
    return bool(re.search(r"\b(merhaba|selam|naber|nasilsin|iyi\s+misin|gunaydin|iyi\s+aksamlar|iyi\s+geceler)\b", qn))


def is_more_detail_cmd(qn: str) -> bool:
    # must override pagination
    return ("daha fazla detay" in qn) or ("daha fazla bilgi" in qn) or ("detayli" in qn) or ("detayli bilgi" in qn) or ("detay" == qn)


def is_more_cmd(qn: str) -> bool:
    # pagination
    return bool(re.search(r"\b(daha\s+fazla|daha)\b", qn))


def is_another_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(baska|baska\s+otel|baska\s+bir)\b", qn))


def is_reco_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(otel\s+oner|otel\s+oneri|tavsiye|onerir\s+misin|guzel\s+otel|en\s+iyi\s+otel|top\s+\d+)\b", qn))


def is_all_list_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(tum\s+liste|hepsini\s+goster)\b", qn))


def is_filter_clear_cmd(qn: str) -> bool:
    return bool(re.search(r"\b(filtreyi\s+kaldir|filtre\s+kaldir|filtreyi\s+temizle|temizle)\b", qn))


def has_reviews_intent(qn: str) -> bool:
    return bool(re.search(r"\b(yorum\w*|degerlendirme\w*|review\w*)\b", qn))


def has_compare_intent(qn: str) -> bool:
    return ("yoksa" in qn) or (" vs " in f" {qn} ") or ("karsilastir" in qn)


def has_var_mi(qn: str) -> bool:
    return bool(re.search(r"\b(var\s+mi|mevcut\s+mu)\b", qn))


def has_detail_intent(qn: str) -> bool:
    return bool(re.search(r"\b(detay|hakkinda|bilgi|adres|telefon|web|url|puan|siralama|olanak|imkan|fiyat)\b", qn))


def wants_all_amenities(qn: str) -> bool:
    return bool(re.search(r"\b(tum\s+olanak|olanaklarin\s+tamami|tüm\s+olanak|tum\s+imkan)\b", qn))


def asks_family(qn: str) -> bool:
    return bool(re.search(r"\b(aile|cocuk|kids)\b", qn)) and ("uygun" in qn or "dostu" in qn)


def is_number_selection(raw: str) -> Optional[int]:
    raw = raw.strip()
    if re.fullmatch(r"\d{1,4}", raw):
        try:
            return int(raw)
        except Exception:
            return None
    return None


STOPWORDS_NAME = {
    "otel", "oteli", "otelde", "oteller", "oner", "oneri", "tavsiye", "goster", "gosterir",
    "daha", "fazla", "baska", "bir", "tane", "yorum", "yorumlar", "yorumlarini", "yorumlarını",
    "havuz", "wifi", "spa", "denize", "sifir", "sıfır", "aile", "cocuk", "çocuk",
    "puan", "yorum", "degerlendirme", "fiyat"
}


def clean_for_name_match(q: str) -> str:
    qn = normalize_text(q)
    toks = [t for t in qn.split() if t and t not in STOPWORDS_NAME]
    return " ".join(toks).strip()


# ============================================================
# Filters (min rating / min reviews) parsing
# ============================================================
def parse_min_rating(qn: str) -> Optional[float]:
    # examples:
    # "puanı 4.6+", "4,7 ve üzeri", "4.5 üstü", "en az 4.6 puan"
    if "puan" not in qn and "rating" not in qn and "ust" not in qn and "uzer" not in qn and "+" not in qn:
        return None

    # (number) (+|ustu|uzeri|ve uzeri)
    m = re.search(r"\b([1-5](?:[.,]\d)?)\s*(\+|ustu|üstu|uzeri|üzeri|ve\s+uzeri|ve\s+üzeri)\b", qn)
    if m:
        val = float(m.group(1).replace(",", "."))
        return val

    m = re.search(r"\b(en\s+az|min|>=)\s*([1-5](?:[.,]\d)?)\b", qn)
    if m:
        val = float(m.group(2).replace(",", "."))
        return val

    # "4.6 puan"
    m = re.search(r"\b([1-5](?:[.,]\d)?)\s*(puan|rating)\b", qn)
    if m:
        val = float(m.group(1).replace(",", "."))
        return val

    return None


def parse_min_reviews(qn: str) -> Optional[int]:
    # examples:
    # "en az 500 yorum", "500+ yorum", "min 300 değerlendirme", "300 yorum ve üzeri"
    m = re.search(r"\b(\d{2,7})\s*\+\s*(yorum|degerlendirme)\b", qn)
    if m:
        return int(m.group(1))

    m = re.search(r"\b(\d{2,7})\s*(yorum|degerlendirme)\s*(ve\s+uzeri|üzeri|uzeri|ustu|üstu)\b", qn)
    if m:
        return int(m.group(1))

    m = re.search(r"\b(en\s+az|min|>=)\s*(\d{2,7})\s*(yorum|degerlendirme)\b", qn)
    if m:
        return int(m.group(2))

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
    # returns "score" (default), "reviews"
    if "en cok yorum" in qn or "en çok yorum" in qn or "yorum sayisi" in qn or "yorum sayısı" in qn:
        return "reviews"
    return "score"


# ============================================================
# Scoring / features
# ============================================================
def fmt_rating(r: Optional[float], rc: Optional[int]) -> str:
    if r is None:
        return "Puan: (veride yok)"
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
    if "otopark" in qn or ("park" in qn and "otopark" in qn):
        keys.append("otopark")
    if "fitness" in qn or "gym" in qn or "spor" in qn:
        keys.append("fitness")
    if "restoran" in qn or "restaurant" in qn:
        keys.append("restoran")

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
    }.get(k, k)


def amenity_exists(h: HotelDoc, key: str) -> Optional[bool]:
    if not key or key not in AMENITY_MAP:
        return None
    aset = {normalize_text(a) for a in h.amenities}
    targets = [normalize_text(x) for x in AMENITY_MAP[key]]
    if any(t in aset for t in targets):
        return True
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
    if h.reviews:
        def key(x: Dict[str, Any]) -> str:
            return str(x.get("published_date") or x.get("date") or "")
        rv_sorted = sorted(h.reviews, key=key, reverse=True)[:k]
        for r in rv_sorted:
            title = (r.get("title") or "").strip()
            rating = r.get("rating")
            text = (r.get("text") or r.get("content") or "").strip()
            text = re.sub(r"\s+", " ", text)
            snippet = text[:280] + ("..." if len(text) > 280 else "")
            if rating is not None:
                out.append(f"- ({rating}/5) {title}\n  {snippet}".strip())
            else:
                out.append(f"- {title}\n  {snippet}".strip())
        return out

    # fallback: try bullets in raw_text
    txt = (h.raw_text or "").strip()
    if not txt:
        return []
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    candidates = [ln for ln in lines if ln.startswith("- ") and len(ln) > 30]
    seen = set()
    for c in candidates:
        cn = normalize_text(c)
        if cn and cn not in seen:
            seen.add(cn)
            out.append(f"- {c[:300]}{'...' if len(c) > 300 else ''}")
        if len(out) >= k:
            break
    return out


# ============================================================
# Session State
# ============================================================
@dataclass
class SessionState:
    pending_province_norm: Optional[str] = None  # "antalya" after user types Antalya
    last_region_norm: Optional[str] = None       # selected region (district)

    last_base_list_ids: List[int] = field(default_factory=list)  # unfiltered region list
    last_list_ids: List[int] = field(default_factory=list)       # filtered list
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

        # name index
        self.name_index: List[Tuple[int, str]] = []
        for i, d in enumerate(docs):
            nn = normalize_text(d.name)
            if nn:
                self.name_index.append((i, nn))

        # region index: region_norm -> list of hotel indices
        self.region_index: Dict[str, List[int]] = {}
        for i, d in enumerate(docs):
            for rn in (d.regions or []):
                rr = canonical_region_norm(rn)
                if not rr:
                    continue
                self.region_index.setdefault(rr, []).append(i)

        # normalize: dedup indices per region
        for rn in list(self.region_index.keys()):
            self.region_index[rn] = sorted(list(set(self.region_index[rn])))

        self.region_norms = set(self.region_index.keys())

    def list_regions_for_antalya(self) -> List[Tuple[str, int]]:
        # For this project we treat *all* indexed regions as Antalya regions,
        # because the KB is already Antalya coast focused in your dataset.
        # We still present in a friendly order: known regions first, then by count.
        counts = {rn: len(ids) for rn, ids in self.region_index.items()}

        preferred = [
            "muratpasa", "lara", "kundu", "konyaalti", "kepez",
            "kemer", "belek", "serik", "manavgat", "side", "alanya",
            "kas", "kalkan", "çıralı", "olympos", "kumluca", "finike", "demre"
        ]

        out: List[Tuple[str, int]] = []
        used = set()

        for rn in preferred:
            if rn in counts and rn not in used:
                used.add(rn)
                out.append((pretty_region_name(rn), counts[rn]))

        # add remaining regions by count
        remaining = [(pretty_region_name(rn), ct) for rn, ct in counts.items() if rn not in used]
        remaining.sort(key=lambda x: x[1], reverse=True)
        out.extend(remaining[:20])  # cap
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
        # exact / locative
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

            if min_rating is not None:
                if h.rating is None or h.rating < min_rating:
                    continue

            if min_reviews is not None:
                if h.review_count is None or h.review_count < min_reviews:
                    continue

            ok = True
            for k in amenity_keys:
                if amenity_exists(h, k) is not True:
                    ok = False
                    break
            if not ok:
                continue

            if require_family:
                if is_family_friendly(h) is not True:
                    continue

            out.append(idx)

        return out

    def fmt_list_page(self, ids: List[int], offset: int, k: int) -> str:
        page = ids[offset: offset + k]
        if not page:
            return "Bu bölgede gösterecek başka otel kalmadı."
        lines = []
        for global_no, idx in enumerate(page, start=offset + 1):
            h = self.docs[idx]
            rating_txt = fmt_rating(h.rating, h.review_count)
            rank = f" | Sıralama: {h.ranking}" if h.ranking else ""
            lines.append(f"{global_no}. {h.name} — {pretty_region_name(canonical_region_norm(h.regions[0])) if h.regions else (h.city or '-')} — {rating_txt}{rank}")
        return "\n".join(lines)

    def find_hotel_by_name(self, q: str) -> Optional[int]:
        qn_raw = normalize_text(q)
        qn = clean_for_name_match(q)
        if len(qn) < 3 and len(qn_raw) < 3:
            return None

        candidates_q = []
        if qn:
            candidates_q.append(qn)
        if qn_raw and qn_raw != qn:
            candidates_q.append(qn_raw)

        hits: List[int] = []
        for qq in candidates_q:
            toks = qq.split()
            if len(qq) < 3 or not toks:
                continue
            for idx, nn in self.name_index:
                if all(t in nn for t in toks):
                    hits.append(idx)
            if hits:
                break

        if hits:
            hits = list(dict.fromkeys(hits))
            hits.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)
            return hits[0]

        # fuzzy fallback (avoid on pagination-ish)
        if any(w in qn_raw for w in ["daha", "fazla", "baska", "tum", "hepsi", "filtre"]):
            return None

        best = (-1, 0.0)
        for idx, nn in self.name_index:
            sc = similarity(qn_raw, nn)
            if sc > best[1]:
                best = (idx, sc)
        return best[0] if best[1] >= 0.62 else None

    def marketing_points(self, h: HotelDoc) -> List[str]:
        pts = []
        if amenity_exists(h, "denize_sifir"):
            pts.append("Denize sıfır konum")
        if amenity_exists(h, "spa"):
            pts.append("Spa & wellness imkanları")
        if amenity_exists(h, "havuz"):
            pts.append("Havuz seçenekleri")
        if is_family_friendly(h) is True:
            pts.append("Aile/çocuk dostu konsept")
        if amenity_exists(h, "wifi"):
            pts.append("Wi-Fi / internet erişimi")
        if amenity_exists(h, "restoran"):
            pts.append("Restoran & yeme-içme")
        return pts[:5]

    def show_hotel_detail(self, idx: int, extra: bool = False, show_all_amenities: bool = False) -> str:
        h = self.docs[idx]
        lines = []
        lines.append(f"🏨 **{h.name}**")

        region_disp = pretty_region_name(h.regions[0]) if h.regions else (h.city or "")
        if region_disp:
            lines.append(f"📍 Bölge: {region_disp}")

        lines.append(f"⭐ {fmt_rating(h.rating, h.review_count)}")
        if h.ranking:
            lines.append(f"🏆 Sıralama: {h.ranking}")
        if h.address:
            lines.append(f"🧭 Adres: {h.address}")

        if h.price_level:
            lines.append(f"💸 Fiyat seviyesi: {h.price_level}")
        if h.price:
            lines.append(f"💰 Fiyat: {h.price}")

        am_limit = 60 if show_all_amenities else (26 if extra else 12)
        am_tr = translate_list(h.amenities, limit=am_limit)
        if am_tr:
            lines.append("✨ Olanaklar: " + ", ".join(am_tr))
            if (not show_all_amenities) and len(h.amenities) > am_limit:
                lines.append("🧾 Not: Daha fazlası için “tüm olanaklar” yazabilirsin.")

        pts = self.marketing_points(h)
        if pts:
            lines.append("💡 Öne çıkan yönler: " + " • ".join(pts))

        fam = is_family_friendly(h)
        if fam is True:
            lines.append("👨‍👩‍👧‍👦 Aile için uygunluk: Veriye göre **aile/çocuk dostu** görünüyor.")
        elif fam is None:
            lines.append("👨‍👩‍👧‍👦 Aile için uygunluk: Bu bilgi veride net değil.")

        if extra:
            # show small snippet from KB text (no invention)
            txt = (h.raw_text or "").strip()
            if txt:
                short = re.sub(r"\s+", " ", txt)
                short = short[:520] + ("..." if len(short) > 520 else "")
                lines.append(f"📝 Ek bilgi (KB metninden): {short}")

            # also show 2 sample reviews if available
            samples = extract_review_samples(h, k=2)
            if samples:
                lines.append("🗣️ Örnek yorumlar:")
                lines.extend(samples)

        if h.phone:
            lines.append(f"☎️ Telefon: {h.phone}")
        if h.url:
            lines.append(f"🔗 Link: {h.url}")

        lines.append("🗣️ İpucu: “yorumları göster”, “havuz var mı”, “spa var mı”, “denize sıfır mı”, “tüm olanaklar”, “daha fazla detay” diye sorabilirsin.")
        return "\n".join(lines)

    def compare(self, left: str, right: str, st: SessionState) -> str:
        i1 = self.find_hotel_by_name(left)
        i2 = self.find_hotel_by_name(right)
        if i1 is None or i2 is None:
            return "Karşılaştırma için iki oteli de net bulamadım. İki otelin adını daha açık yazar mısın? (Örn: “X mi yoksa Y mi daha iyi?”)"

        h1, h2 = self.docs[i1], self.docs[i2]
        st.last_hotel_idx = i1

        def core(h: HotelDoc) -> Tuple[float, int]:
            return (h.rating or 0.0, h.review_count or 0)

        r1, c1 = core(h1)
        r2, c2 = core(h2)
        winner = h1 if (r1, c1) >= (r2, c2) else h2

        def am_short(h: HotelDoc) -> str:
            am = translate_list(h.amenities, limit=8)
            return ", ".join(am) if am else "Bu bilgi veride mevcut değil."

        lines = []
        lines.append("🔎 Karşılaştırma:")
        lines.append(f"1) **{h1.name}** — {fmt_rating(h1.rating, h1.review_count)}" + (f" — {h1.ranking}" if h1.ranking else ""))
        lines.append(f"2) **{h2.name}** — {fmt_rating(h2.rating, h2.review_count)}" + (f" — {h2.ranking}" if h2.ranking else ""))

        lines.append("")
        lines.append(f"✨ {h1.name} (olanak özeti): {am_short(h1)}")
        lines.append(f"✨ {h2.name} (olanak özeti): {am_short(h2)}")

        lines.append("")
        lines.append(f"✅ Genel olarak (puan + yorum sayısı) daha iyi görünen: **{winner.name}**")
        lines.append("İstersen “1” veya “2” yaz, seçtiğin otelin detayına gideyim.")
        return "\n".join(lines)

    def answer(self, raw: str, st: SessionState) -> str:
        raw = raw.strip()
        qn = normalize_text(raw)

        # 0) Greeting
        if contains_greeting(qn):
            return "Merhaba! 🙂 Antalya’da hangi ilçe/bölgede otel arıyorsun? (Örn: “Kemer”, “Belek”, “Lara”, “Manavgat”, “Side”)"

        # 1) More detail (must override pagination)
        if is_more_detail_cmd(qn):
            if st.last_hotel_idx is None:
                return "Detay için önce bir otel seçelim 🙂 (Listeden numara yazabilir veya otel adını yazabilirsin.)"
            return self.show_hotel_detail(st.last_hotel_idx, extra=True)

        # 2) Antalya -> list regions with counts
        if qn == "antalya":
            st.pending_province_norm = "antalya"
            regs = self.list_regions_for_antalya()
            if regs:
                formatted = ", ".join([f"{name} ({ct})" for name, ct in regs])
                return (
                    "Antalya için hangi ilçe/bölgede otel arıyorsun? (parantez içi: otel sayısı)\n"
                    f"Seçenekler: {formatted}\n"
                    "Örn: “Kemer” yaz veya “Lara’da 4.6+ puan 500+ yorum otel öner” yaz."
                )
            return "Antalya için bölgeleri çıkaramadım. Bir ilçe/bölge yazar mısın? (Kemer/Belek/Manavgat/Lara)"

        # 3) Filter clear
        if is_filter_clear_cmd(qn):
            if st.last_base_list_ids:
                st.last_list_ids = st.last_base_list_ids[:]
                st.last_offset = 0
                st.last_filters_desc = ""
                return "Filtreleri kaldırdım ✅ Liste:\n\n" + self.fmt_list_page(st.last_list_ids, 0, st.last_page_size)
            return "Kaldırılacak bir filtre yok. 🙂"

        # 4) Pagination / another
        if (is_more_cmd(qn) or is_another_cmd(qn)) and (not is_more_detail_cmd(qn)):
            if not st.last_list_ids:
                return "Önce bir ilçe/bölge seçelim 🙂 (Örn: “Antalya”, sonra “Kemer”)"
            st.last_offset += st.last_page_size
            page_text = self.fmt_list_page(st.last_list_ids, st.last_offset, st.last_page_size)
            return page_text + "\n\nİpucu: Detay için numarayı yaz (örn: 7)."

        # 5) Full list
        if is_all_list_cmd(qn):
            if not st.last_list_ids:
                return "Önce bir ilçe/bölge seçelim 🙂 (Örn: “Kemer” / “Alanya” / “Belek”)"
            total = len(st.last_list_ids)
            cap = 120
            if total <= cap:
                return self.fmt_list_page(st.last_list_ids, 0, total)
            txt = self.fmt_list_page(st.last_list_ids, 0, cap)
            return txt + f"\n\n(Not: Liste uzun olduğu için ilk {cap} oteli gösterdim. Kalan {total - cap} için “daha fazla” yaz.)"

        # 6) Compare
        if has_compare_intent(qn):
            parts = re.split(r"\byoksa\b|\bvs\b", raw, maxsplit=1, flags=re.I)
            if len(parts) >= 2:
                return self.compare(parts[0].strip(), parts[1].strip(), st)

        # 7) Number selection (absolute index in current list)
        sel = is_number_selection(raw)
        if sel is not None and st.last_list_ids:
            if 1 <= sel <= len(st.last_list_ids):
                idx = st.last_list_ids[sel - 1]
                st.last_hotel_idx = idx
                return self.show_hotel_detail(idx)
            return f"Geçerli aralık: 1 - {len(st.last_list_ids)}"

        # 8) All amenities
        if wants_all_amenities(qn):
            if st.last_hotel_idx is None:
                return "Tüm olanaklar için önce bir otel seçelim 🙂 (Listeden numara yazabilir veya otel adını yazabilirsin.)"
            return self.show_hotel_detail(st.last_hotel_idx, show_all_amenities=True)

        # 9) Reviews intent
        if has_reviews_intent(qn):
            idx = self.find_hotel_by_name(raw)
            if idx is None and st.last_hotel_idx is not None:
                idx = st.last_hotel_idx
            if idx is None:
                return "Hangi otelin yorumlarını istiyorsun? (Otel adını yaz veya listeden numara seç)"
            st.last_hotel_idx = idx
            h = self.docs[idx]
            samples = extract_review_samples(h, k=3)
            if not samples:
                return f"**{h.name}** için yorum metni KB’de yok. Linkten inceleyebilirsin:\n{h.url or 'Bu bilgi veride mevcut değil.'}"
            return f"📝 **{h.name}** için örnek yorumlar:\n" + "\n".join(samples)

        # 10) Amenity var mı?
        if has_var_mi(qn):
            keys = extract_amenity_keys_multi(qn)
            if keys:
                idx = self.find_hotel_by_name(raw)
                if idx is None and st.last_hotel_idx is not None:
                    idx = st.last_hotel_idx
                if idx is None:
                    return "Hangi otel için soruyorsun? (Otel adını yaz veya listeden numara seç)"
                st.last_hotel_idx = idx
                h = self.docs[idx]

                lines = []
                for k in keys:
                    ok = amenity_exists(h, k)
                    label = human_key_tr(k)
                    if ok is True:
                        lines.append(f"Evet ✅ **{h.name}** otelinde **{label}** var.")
                    else:
                        lines.append(f"Veriye göre **{h.name}** otelinde **{label}** bilgisi geçmiyor.")
                return "\n".join(lines)

        # 11) Family suitability
        if asks_family(qn):
            idx = self.find_hotel_by_name(raw)
            if idx is None and st.last_hotel_idx is not None:
                idx = st.last_hotel_idx
            if idx is None:
                return "Hangi otel için soruyorsun? (Örn: “X Hotel aile için uygun mu” ya da listeden numara seç)"
            st.last_hotel_idx = idx
            h = self.docs[idx]
            fam = is_family_friendly(h)
            if fam is True:
                return f"Evet — veriye göre **{h.name}** aile/çocuk dostu görünüyor."
            return f"**{h.name}** için veride aile/çocuk uygunluğu net değil."

        # 12) Region selection + filters
        region_norm = self.region_from_query(qn)
        if st.pending_province_norm == "antalya" and region_norm is None:
            region_norm = self.fuzzy_region(qn)

        # filters from query
        amenity_keys = extract_amenity_keys_multi(qn)
        min_rating = parse_min_rating(qn)
        min_reviews = parse_min_reviews(qn)
        require_family = ("aile" in qn or "cocuk" in qn or "kids" in qn)
        page_size = parse_top_n(qn)
        sort_pref = parse_sort_pref(qn)

        # "denize sıfır olanları göster" after list exists -> filter base list
        wants_filter_show = ("olanlari" in qn or "sadece" in qn or "filtrele" in qn or "goster" in qn)

        if region_norm is None and st.last_base_list_ids and wants_filter_show and (amenity_keys or min_rating is not None or min_reviews is not None or require_family):
            filtered = self.apply_filters(st.last_base_list_ids, amenity_keys, require_family, min_rating, min_reviews)
            st.last_list_ids = filtered
            st.last_offset = 0
            st.last_sort_pref = st.last_sort_pref or "score"

            desc_parts = []
            if amenity_keys:
                desc_parts.extend([human_key_tr(k) for k in amenity_keys])
            if require_family:
                desc_parts.append("aile/çocuk dostu")
            if min_rating is not None:
                desc_parts.append(f"puan ≥ {min_rating:.1f}")
            if min_reviews is not None:
                desc_parts.append(f"yorum ≥ {min_reviews}")
            st.last_filters_desc = " + ".join(desc_parts)

            if not filtered:
                return f"Bu filtrelerle eşleşen otel bulamadım. (Filtre: {st.last_filters_desc})\nİstersen “filtreyi kaldır” yaz."
            head = f"Filtrelenmiş liste (Filtre: {st.last_filters_desc}) — ilk {st.last_page_size}:"
            return head + "\n" + self.fmt_list_page(filtered, 0, st.last_page_size) + "\n\nİpucu: “daha fazla” veya numara (örn: 3)."

        # region selection or recommendation request
        if is_reco_cmd(qn) or region_norm is not None:
            if region_norm is None:
                return "Hangi ilçe/bölgede otel arıyorsun? (Örn: “Kemer”, “Belek”, “Lara”, “Manavgat”, “Side”)"

            st.pending_province_norm = None
            st.last_region_norm = region_norm

            if page_size is not None and 1 <= page_size <= 30:
                st.last_page_size = page_size
            st.last_sort_pref = sort_pref

            base_ids = self.hotels_in_region(region_norm, sort_pref=sort_pref)
            if not base_ids:
                return "Bu bölgede otel bulamadım. Başka bir ilçe/bölge dener misin?"

            filtered_ids = self.apply_filters(base_ids, amenity_keys, require_family, min_rating, min_reviews)

            st.last_base_list_ids = base_ids
            st.last_list_ids = filtered_ids if (amenity_keys or require_family or min_rating is not None or min_reviews is not None) else base_ids
            st.last_offset = 0

            # filters text
            desc_parts = []
            if amenity_keys:
                desc_parts.extend([human_key_tr(k) for k in amenity_keys])
            if require_family:
                desc_parts.append("aile/çocuk dostu")
            if min_rating is not None:
                desc_parts.append(f"puan ≥ {min_rating:.1f}")
            if min_reviews is not None:
                desc_parts.append(f"yorum ≥ {min_reviews}")
            st.last_filters_desc = " + ".join(desc_parts)

            region_disp = pretty_region_name(region_norm)
            page_text = self.fmt_list_page(st.last_list_ids, 0, st.last_page_size)

            if st.last_filters_desc:
                return (
                    f"{region_disp} için öneriler (Filtre: {st.last_filters_desc}) — ilk {st.last_page_size}:\n"
                    f"{page_text}\n\n"
                    "İpucu: “daha fazla” ile devam edebilirsin. Detay için numarayı yaz (örn: 3)."
                )

            return (
                f"{region_disp} için öneriler (ilk {st.last_page_size}):\n"
                f"{page_text}\n\n"
                "İpucu: “daha fazla” ile devam edebilirsin. Detay için numarayı yaz (örn: 3)."
            )

        # 13) Detail intent by name or follow-up
        if has_detail_intent(qn):
            idx = self.find_hotel_by_name(raw)
            if idx is None and st.last_hotel_idx is not None:
                idx = st.last_hotel_idx
            if idx is None:
                return "Hangi otel hakkında bilgi istersin? (Otel adını yazabilir veya listeden numara seçebilirsin.)"
            st.last_hotel_idx = idx
            return self.show_hotel_detail(idx)

        # 14) Try hotel name anyway
        idx = self.find_hotel_by_name(raw)
        if idx is not None:
            st.last_hotel_idx = idx
            return self.show_hotel_detail(idx)

        return "Anladım 🙂 “Antalya” yazıp ilçe seçebilir veya direkt “Kemer”, “Belek”, “Lara”, “Side” gibi bir bölge yazabilirsin."


# ============================================================
# Auto-test sets (structured, repeatable)
# ============================================================
AUTO_TEST_SETS: Dict[str, List[str]] = {
    "1": [
        "antalya",
        "kemer",
        "1",
        "bu otelin yorumlarını göster",
        "bu otelde havuz var mı",
        "denize sıfır mı",
        "daha fazla detay",
        "tüm olanaklar",
        "daha fazla",
        "7",
    ],
    "2": [
        "antalya",
        "lara",
        "lara 4.6+ puan 500+ yorum otel öner",
        "daha fazla",
        "3",
        "wifi var mı",
        "spa var mı",
    ],
    "3": [
        "manavgat 4,6 ve üzeri en az 1000 yorum denize sıfır otel öner",
        "daha fazla",
        "2",
        "yorumları göster",
    ],
    "4": [
        "kemer denize sıfır havuzlu aile oteli öner",
        "daha fazla",
        "2",
        "aile için uygun mu",
        "daha fazla detay",
    ],
    "5": [
        "antalya",
        "side",
        "top 10",
        "5",
        "bu otelde havuz var mı",
    ],
    "6": [
        "antalya",
        "kemer",
        "denize sıfır olanları göster",
        "puanı 4.6+ olanları göster",
        "en az 500 yorum olanları göster",
        "filtreyi kaldır",
    ],
    "7": [
        "Maxx Royal Kemer Resort mi yoksa Crystal De Luxe Resort & Spa mi daha iyi",
        "1",
        "yorumları göster",
    ]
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


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True, help="Prepared klasörü (hotel_kb_v2.jsonl bu klasörde olmalı)")
    ap.add_argument("--kb-file", default="hotel_kb_v2.jsonl", help="KB dosya adı (varsayılan: hotel_kb_v2.jsonl)")
    ap.add_argument("--page-size", type=int, default=5)
    ap.add_argument("--auto-test", default="", help="Otomatik test: 1..7 / all")
    args = ap.parse_args()

    kb_path = os.path.join(args.prepared_dir, args.kb_file)
    if not os.path.exists(kb_path):
        raise FileNotFoundError(f"KB bulunamadı: {kb_path}")

    docs = load_kb_jsonl(kb_path)
    chat = PreparedHotelChat(docs)

    print("=" * 80)
    print("RAG CHAT TEST (prepared KB v6 - real region index + rating/review thresholds + stronger followups)")
    print("=" * 80)
    print(f"[INFO] kb={kb_path} loaded_docs={len(docs)} regions={len(chat.region_norms)}")
    print("İpucu: “Antalya” → ilçe/bölge → numara → “yorumları göster / havuz var mı / daha fazla detay / tüm olanaklar”")
    print("Filtre örnekleri: “Lara 4.6+ puan 500+ yorum”, “en az 1000 yorum”, “4,7 ve üzeri”")
    print("Auto test: --auto-test 1 (veya all)")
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
