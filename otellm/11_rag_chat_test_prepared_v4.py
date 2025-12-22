# 11_rag_chat_test_prepared_v4.py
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


# ----------------------------
# TR translations for amenities/tags (extendable)
# ----------------------------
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
    "breakfast available": "Kahvaltı",
    "breakfast": "Kahvaltı",
    "bar": "Bar",
    "fitness center": "Fitness salonu",
    "gym": "Spor salonu",
    "spa": "Spa & wellness",
    "sauna": "Sauna",
    "steam room": "Buhar odası",
    "hammam": "Hamam",
    "turkish bath": "Türk hamamı",
    "beachfront": "Denize sıfır",
    "beach access": "Plaj erişimi",
    "private beach": "Özel plaj",
    "parking": "Otopark",
    "free parking": "Ücretsiz otopark",
    "room service": "Oda servisi",
    "air conditioning": "Klima",
    "non smoking rooms": "Sigara içilmeyen odalar",
    "non smoking hotel": "Sigara içilmeyen otel",
    "laundry service": "Çamaşır hizmeti",
    "dry cleaning": "Kuru temizleme",
    "shuttle bus service": "Transfer servisi",
    "airport transportation": "Havalimanı transferi",
    "kids activities": "Çocuk aktiviteleri",
    "kids club": "Çocuk kulübü",
    "family rooms": "Aile odaları",
    "wheelchair access": "Engelli erişimi",
    "suites": "Suit odalar",
    "suite": "Suit oda",
    "refrigerator in room": "Odada buzdolabı",
    "kitchenette": "Mini mutfak",
    "baggage storage": "Bagaj muhafazası",
    "24 hour front desk": "24 saat resepsiyon",
    "24-hour front desk": "24 saat resepsiyon",
    "pets allowed": "Evcil hayvan kabul edilir",
    "pet friendly": "Evcil hayvan dostu",
    "balcony": "Balkon",
    "private balcony": "Özel balkon",
}

TAG_TR = {
    "kids_friendly": "Aile/çocuk dostu",
    "kids friendly": "Aile/çocuk dostu",
    "family friendly": "Aile/çocuk dostu",
    "breakfast": "Kahvaltı",
    "pool": "Havuz",
    "spa": "Spa",
    "beachfront": "Denize sıfır",
    "wifi": "Wi-Fi",
    "parking": "Otopark",
    "restaurant": "Restoran",
}

def _norm_phrase(s: str) -> str:
    return normalize_text(s).replace("  ", " ").strip()

def to_turkish_phrase(s: str) -> str:
    raw = (s or "").strip()
    if not raw:
        return ""
    n = _norm_phrase(raw).replace("/", " ").replace("-", " ")
    n = re.sub(r"\s+", " ", n).strip()
    if n in PHRASE_TR:
        return PHRASE_TR[n]
    return raw

def translate_list(items: List[str], limit: int = 14) -> List[str]:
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


# ----------------------------
# Antalya district hints
# ----------------------------
ANTALYA_DISTRICT_HINTS = [
    "Muratpaşa", "Konyaaltı", "Kepez", "Lara", "Kundu",
    "Kemer", "Belek", "Serik",
    "Manavgat", "Side",
    "Alanya",
    "Kaş", "Kalkan",
    "Çıralı", "Cirali", "Olympos", "Olimpos",
    "Kumluca", "Finike", "Demre",
]


# ----------------------------
# Parsing prepared KB docs
# ----------------------------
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
}

RE_RANKING_IN = re.compile(r"(?i)\bhotels\s+in\s+([A-Za-zÇĞİÖŞÜçğıöşü\s\-]+)\b")
RE_RANKING_HASH = re.compile(r"(?i)#\d+\s+of\s+\d+\s+hotels\s+in\s+([A-Za-zÇĞİÖŞÜçğıöşü\s\-]+)")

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

def _infer_city_from_ranking(ranking: str) -> str:
    if not ranking:
        return ""
    m = RE_RANKING_HASH.search(ranking) or RE_RANKING_IN.search(ranking)
    if not m:
        return ""
    c = (m.group(1) or "").strip()
    c = re.sub(r"\bprovince\b", "", c, flags=re.I).strip()
    if "," in c:
        c = c.split(",")[0].strip()
    c = re.sub(r"\s+", " ", c).strip()
    return c

def _infer_city_from_address(address: str) -> str:
    if not address:
        return ""
    an = normalize_text(address)
    for d in ANTALYA_DISTRICT_HINTS:
        dn = normalize_text(d)
        if re.search(rf"\b{re.escape(dn)}\b", an):
            return d.replace("Cirali", "Çıralı").replace("Olimpos", "Olympos")
    toks = [t for t in an.split() if t.isalpha() and len(t) >= 3]
    if toks:
        blacklist = {"turkiye", "turkey", "antalya", "province", "district", "mah", "mh", "cad", "sok", "no"}
        for t in reversed(toks):
            if t not in blacklist:
                return t.title()
    return ""

def _infer_city(obj: Dict[str, Any], text: str, address: str, ranking: str) -> str:
    addr = obj.get("address")
    if isinstance(addr, dict):
        c = (addr.get("city") or "").strip()
        if c:
            return c
    if text:
        m = RE_LINE["city"].search(text)
        if m:
            c = (m.group(1) or "").strip()
            c = c.split(",")[0].strip()
            if c:
                return c
    c = _infer_city_from_ranking(ranking)
    if c:
        return c
    c = _infer_city_from_address(address)
    if c:
        return c
    if text:
        c2 = _infer_city_from_ranking(text)
        if c2:
            return c2
        c3 = _infer_city_from_address(text)
        if c3:
            return c3
    return ""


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
    tags: List[str] = field(default_factory=list)
    amenities: List[str] = field(default_factory=list)
    reviews: List[Dict[str, Any]] = field(default_factory=list)   # if available
    raw_text: str = ""                                            # for extra info extraction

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
    if not city:
        city = _infer_city(obj, text=text, address=address, ranking=ranking)

    doc_id = str(obj.get("location_id") or obj.get("id") or meta.get("location_id") or meta.get("id") or obj.get("doc_id") or fallback_id)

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
        tags=[t.strip() for t in tags if isinstance(t, str) and t.strip()],
        amenities=[a.strip() for a in amenities if isinstance(a, str) and a.strip()],
        reviews=reviews,
        raw_text=text or "",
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


# ----------------------------
# Intents / patterns
# ----------------------------
GREET_PAT = re.compile(r"\b(merhaba|selam|naber|nasilsin|nasılsın|iyi misin|günaydın|iyi akşamlar|iyi geceler)\b", re.I)

MORE_PAT = re.compile(r"\b(daha\s+fazla|daha)\b", re.I)
ANOTHER_PAT = re.compile(r"\b(başka|baska)\b", re.I)

RECO_PAT = re.compile(r"\b(otel\s+oner|otel\s+öner|tavsiye|onerir\s+misin|önerir\s+misin|guzel\s+otel|en\s+iyi\s+otel|otel\s+önerisi)\b", re.I)

REVIEWS_PAT = re.compile(r"\b(yorum|yorumlar|değerlendirme|review)\b", re.I)
ALL_LIST_PAT = re.compile(r"\b(tum\s+liste|tüm\s+liste|hepsini\s+goster|hepsini\s+göster)\b", re.I)

AMENITY_ASK_PAT = re.compile(r"\b(var\s+mi|var\s+mı|mevcut\s+mu|mevcut\s+mü)\b", re.I)

DETAIL_PAT = re.compile(r"\b(detay|hakkinda|hakkında|bilgi|adres|telefon|web|url|puan|siralama|sıralama|olanak|imkan|imkân)\b", re.I)

FAMILY_PAT = re.compile(r"\b(aile|cocuk|çocuk|kids)\b", re.I)

STOPWORDS_NAME = {
    "otel", "oteli", "otelde", "oteller", "oner", "öner", "tavsiye", "goster", "göster",
    "daha", "fazla", "baska", "başka", "lütfen", "lutfen", "bir", "tane", "yorum", "yorumlar",
    "havuz", "wifi", "spa", "denize", "sifir", "sıfır"
}

def clean_for_name_match(q: str) -> str:
    qn = normalize_text(q)
    toks = [t for t in qn.split() if t and t not in STOPWORDS_NAME]
    return " ".join(toks).strip()

def is_number_selection(q: str) -> Optional[int]:
    q = q.strip()
    if re.fullmatch(r"\d{1,4}", q):
        try:
            return int(q)
        except Exception:
            return None
    return None


# ----------------------------
# Helpers
# ----------------------------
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

def is_family_friendly(h: HotelDoc) -> Optional[bool]:
    tags_norm = {normalize_text(t.replace("_", " ")) for t in h.tags}
    am_norm = {normalize_text(a) for a in h.amenities}
    yes_signals = {
        "kids friendly", "family friendly", "aile", "cocuk", "çocuk",
        "kids club", "kids activities", "family rooms", "babysitting"
    }
    if any(s in tags_norm for s in yes_signals):
        return True
    if any(("kids" in x) or ("family" in x) or ("babysit" in x) for x in am_norm):
        return True
    return None

AMENITY_MAP = {
    "havuz": ["pool", "indoor pool", "outdoor pool", "kids pool", "water park", "aqua park", "waterslide"],
    "wifi": ["wifi", "free wifi", "internet", "free internet", "public wifi"],
    "spa": ["spa", "sauna", "steam room", "hammam", "turkish bath"],
    "denize sifir": ["beachfront"],
    "plaj": ["beach access", "private beach", "beachfront"],
    "otopark": ["parking", "free parking"],
    "fitness": ["fitness center", "gym", "health club"],
    "restoran": ["restaurant"],
}

def extract_amenity_key(qn: str) -> Optional[str]:
    # normalize keywords in Turkish
    if "havuz" in qn:
        return "havuz"
    if "wifi" in qn or "wi fi" in qn or "internet" in qn:
        return "wifi"
    if "spa" in qn or "hamam" in qn or "sauna" in qn:
        return "spa"
    if ("denize" in qn and ("sifir" in qn or "sıfır" in qn)) or "beachfront" in qn:
        return "denize sifir"
    if "plaj" in qn or "sahil" in qn or "beach" in qn:
        return "plaj"
    if "otopark" in qn or "park" in qn:
        return "otopark"
    if "fitness" in qn or "gym" in qn or "spor" in qn:
        return "fitness"
    if "restoran" in qn or "restaurant" in qn:
        return "restoran"
    return None

def amenity_exists(h: HotelDoc, key: str) -> Optional[bool]:
    if not key or key not in AMENITY_MAP:
        return None
    aset = {normalize_text(a) for a in h.amenities}
    targets = [normalize_text(x) for x in AMENITY_MAP[key]]
    if any(t in aset for t in targets):
        return True
    # fallback: search in raw_text if amenities missing
    rt = normalize_text(h.raw_text)
    if any(t in rt for t in targets):
        return True
    return False

def extract_review_samples(h: HotelDoc, k: int = 3) -> List[str]:
    out: List[str] = []
    # 1) structured reviews if available
    if h.reviews:
        # sort by date if possible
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

    # 2) raw text heuristic
    txt = h.raw_text or ""
    if not txt:
        return []
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    candidates = []
    # common bullet patterns
    for ln in lines:
        if re.search(r"\(\s*[0-5](?:\.[0-9])?\s*/\s*5\s*\)", ln) or re.search(r"\b\d\s*/\s*5\b", ln):
            candidates.append(ln)
        elif ln.startswith("- ") and len(ln) > 25:
            candidates.append(ln)

    # keep first k distinct
    seen = set()
    for c in candidates:
        cn = normalize_text(c)
        if cn and cn not in seen:
            seen.add(cn)
            out.append(f"- {c[:300]}{'...' if len(c) > 300 else ''}")
        if len(out) >= k:
            break
    return out


# ----------------------------
# Session State
# ----------------------------
@dataclass
class SessionState:
    last_city_norm: Optional[str] = None
    last_list_ids: List[int] = field(default_factory=list)   # sorted hotel idx list for current city
    last_offset: int = 0
    last_page_size: int = 5
    pending_province_norm: Optional[str] = None
    last_hotel_idx: Optional[int] = None  # currently selected hotel (detail context)


# ----------------------------
# Chat Engine
# ----------------------------
class PreparedHotelChat:
    def __init__(self, docs: List[HotelDoc]):
        self.docs = docs
        self.name_index: List[Tuple[int, str]] = []
        self.city_norm_to_display: Dict[str, str] = {}
        self.city_norms: set[str] = set()

        for i, d in enumerate(self.docs):
            nn = normalize_text(d.name)
            if nn:
                self.name_index.append((i, nn))
            cn = normalize_text(d.city)
            if cn:
                self.city_norms.add(cn)
                self.city_norm_to_display.setdefault(cn, d.city.strip())

    # ---- city helpers ----
    def city_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for d in self.docs:
            cn = normalize_text(d.city)
            if not cn:
                continue
            counts[cn] = counts.get(cn, 0) + 1
        return counts

    def list_districts_for_antalya(self) -> List[Tuple[str, int]]:
        counts = self.city_counts()
        present: List[Tuple[str, int]] = []
        for h in ANTALYA_DISTRICT_HINTS:
            hn = normalize_text(h)
            if hn in counts:
                present.append((h.replace("Cirali", "Çıralı").replace("Olimpos", "Olympos"), counts[hn]))

        if present:
            present.sort(key=lambda x: x[1], reverse=True)
            return present

        # fallback: show top cities by count
        top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:14]
        out = []
        for cn, ct in top:
            out.append((self.city_norm_to_display.get(cn, cn.title()), ct))
        return out

    def fuzzy_city(self, q_norm: str) -> Optional[str]:
        if not self.city_norms or len(q_norm) < 3:
            return None
        best = ("", 0.0)
        for cn in self.city_norms:
            sc = similarity(q_norm, cn)
            if sc > best[1]:
                best = (cn, sc)
        return best[0] if best[1] >= 0.60 else None

    def city_from_query(self, q_norm: str) -> Optional[str]:
        if q_norm in self.city_norms:
            return q_norm
        m = re.search(r"\b([a-z0-9]{3,})\s*(da|de|ta|te)\b", q_norm)
        if m:
            cand = m.group(1)
            if cand in self.city_norms:
                return cand
        toks = q_norm.split()
        for t in toks:
            if t in self.city_norms:
                return t
        return None

    # ---- listing ----
    def hotels_in_city(self, city_norm: str) -> List[int]:
        ids = [i for i, d in enumerate(self.docs) if normalize_text(d.city) == city_norm]
        ids.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)
        return ids

    def fmt_list_page(self, ids: List[int], offset: int, k: int) -> str:
        page = ids[offset: offset + k]
        if not page:
            return "Bu bölgede gösterecek başka otel kalmadı."
        lines = []
        for global_no, idx in enumerate(page, start=offset + 1):  # <-- 6,7,8.. devam
            h = self.docs[idx]
            rating_txt = fmt_rating(h.rating, h.review_count)
            rank = f" | Sıralama: {h.ranking}" if h.ranking else ""
            lines.append(f"{global_no}. {h.name} — {h.city or '-'} — {rating_txt}{rank}")
        return "\n".join(lines)

    # ---- entity ----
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

        # fuzzy fallback (avoid pagination words)
        if any(w in qn_raw for w in ["daha", "fazla", "baska", "başka", "tum", "tüm"]):
            return None

        best = (-1, 0.0)
        for idx, nn in self.name_index:
            sc = similarity(qn_raw, nn)
            if sc > best[1]:
                best = (idx, sc)
        return best[0] if best[1] >= 0.62 else None

    # ---- detail ----
    def marketing_points(self, h: HotelDoc) -> List[str]:
        pts = []
        if amenity_exists(h, "denize sifir"):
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
        return pts[:4]

    def show_hotel_detail(self, idx: int, extra: bool = False) -> str:
        h = self.docs[idx]
        lines = []
        lines.append(f"🏨 **{h.name}**")
        if h.city:
            lines.append(f"📍 Bölge: {h.city}")
        lines.append(f"⭐ {fmt_rating(h.rating, h.review_count)}")
        if h.ranking:
            lines.append(f"🏆 Sıralama: {h.ranking}")
        if h.address:
            lines.append(f"🧭 Adres: {h.address}")

        am_tr = translate_list(h.amenities, limit=(22 if extra else 12))
        if am_tr:
            lines.append("✨ Öne çıkan olanaklar: " + ", ".join(am_tr))

        pts = self.marketing_points(h)
        if pts:
            lines.append("💡 Öne çıkan yönler: " + " • ".join(pts))

        tags_tr = []
        for t in h.tags[:12]:
            tn = normalize_text(t.replace("_", " "))
            tags_tr.append(TAG_TR.get(tn, t.replace("_", " ")))
        tags_tr = [x for x in tags_tr if x]
        if tags_tr:
            lines.append("🧩 Özet etiketler: " + ", ".join(list(dict.fromkeys(tags_tr))[:10]))

        fam = is_family_friendly(h)
        if fam is True:
            lines.append("👨‍👩‍👧‍👦 Aile için uygunluk: Veriye göre **aile/çocuk dostu** görünüyor.")
        elif fam is None:
            lines.append("👨‍👩‍👧‍👦 Aile için uygunluk: Bu bilgi veride net değil.")

        if h.phone:
            lines.append(f"☎️ Telefon: {h.phone}")
        if h.url:
            lines.append(f"🔗 Link: {h.url}")

        lines.append("🗣️ İpucu: “yorumları göster”, “havuz var mı”, “spa var mı”, “daha fazla detay” diye sorabilirsin.")
        return "\n".join(lines)

    # ---- main answer ----
    def answer(self, q: str, st: SessionState) -> str:
        raw = q.strip()
        qn = normalize_text(raw)

        # Greeting
        if GREET_PAT.search(raw):
            return "Merhaba! 🙂 Antalya’da hangi ilçe/bölgede otel arıyorsun? (Örn: “Kemer”, “Belek”, “Muratpaşa” veya “Belek’te otel öner”)"

        # Antalya: show districts with counts
        if qn == "antalya":
            st.pending_province_norm = "antalya"
            districts = self.list_districts_for_antalya()
            if districts:
                formatted = ", ".join([f"{name} ({ct})" for name, ct in districts])
                return (
                    "Antalya için hangi ilçe/bölgede otel arıyorsun? (parantez içi: otel sayısı)\n"
                    f"Seçenekler: {formatted}\n"
                    "Örn: “Kemer” yaz veya “Belek’te otel öner” yaz."
                )
            return "Antalya için bölgeleri çıkaramadım. Bir ilçe/bölge yazar mısın? (Kemer/Belek/Manavgat/Lara)"

        # Pagination
        if MORE_PAT.search(raw) or ANOTHER_PAT.search(raw):
            if not st.last_list_ids:
                return "Önce bir ilçe/bölge seçelim 🙂 (Örn: “Antalya”, sonra “Kemer”)"
            st.last_offset += st.last_page_size
            page_text = self.fmt_list_page(st.last_list_ids, st.last_offset, st.last_page_size)
            return page_text + "\n\nİpucu: Detay için numarayı yaz (örn: 7)."

        # Full list
        if ALL_LIST_PAT.search(raw):
            if not st.last_list_ids:
                return "Önce bir ilçe/bölge seçelim 🙂 (Örn: “Kemer” / “Alanya” / “Belek”)"
            total = len(st.last_list_ids)
            max_all = 80
            if total <= max_all:
                return self.fmt_list_page(st.last_list_ids, 0, total)
            # safe cap
            txt = self.fmt_list_page(st.last_list_ids, 0, max_all)
            return txt + f"\n\n(Not: Liste çok uzun olduğu için ilk {max_all} oteli gösterdim. Kalan {total - max_all} için “daha fazla” yaz.)"

        # Select by number (absolute index in current list)
        sel = is_number_selection(raw)
        if sel is not None and st.last_list_ids:
            if 1 <= sel <= len(st.last_list_ids):
                idx = st.last_list_ids[sel - 1]
                st.last_hotel_idx = idx
                return self.show_hotel_detail(idx)
            return f"Geçerli aralık: 1 - {len(st.last_list_ids)}"

        # Amenity check follow-up (havuz var mı / spa var mı ...)
        if AMENITY_ASK_PAT.search(raw):
            key = extract_amenity_key(qn)
            if key:
                idx = self.find_hotel_by_name(raw)
                if idx is None and st.last_hotel_idx is not None:
                    idx = st.last_hotel_idx
                if idx is None:
                    return "Hangi otel için soruyorsun? (Otel adını yaz veya listeden numara seç)"
                h = self.docs[idx]
                st.last_hotel_idx = idx
                ok = amenity_exists(h, key)
                key_tr = {"havuz":"havuz", "wifi":"Wi-Fi", "spa":"spa", "denize sifir":"denize sıfır", "plaj":"plaj", "otopark":"otopark", "fitness":"fitness", "restoran":"restoran"}[key]
                if ok is True:
                    return f"Evet ✅ **{h.name}** otelinde **{key_tr}** var."
                return f"Veriye göre **{h.name}** otelinde **{key_tr}** bilgisi bulunmuyor (veride geçmiyor)."

        # Reviews intent (works with “bu otelin yorumlarını göster”)
        if REVIEWS_PAT.search(raw):
            idx = self.find_hotel_by_name(raw)
            if idx is None and st.last_hotel_idx is not None:
                idx = st.last_hotel_idx
            if idx is None:
                return "Hangi otelin yorumlarını istiyorsun? (Otel adını yaz veya listeden numara seç)"
            h = self.docs[idx]
            st.last_hotel_idx = idx
            samples = extract_review_samples(h, k=3)
            if not samples:
                # prepared KB’de yorum text’i yoksa linke yönlendir (uydurma yok)
                return f"**{h.name}** için yorum metni KB’de yok. Linkten inceleyebilirsin:\n{h.url or 'Bu bilgi veride mevcut değil.'}"
            return f"📝 **{h.name}** için örnek yorumlar:\n" + "\n".join(samples)

        # “daha fazla detay” komutu
        if "daha fazla detay" in qn or "detayli" in qn or "detaylı" in qn:
            if st.last_hotel_idx is None:
                return "Hangi otel için detay istiyorsun? (Otel adı yaz veya listeden numara seç)"
            return self.show_hotel_detail(st.last_hotel_idx, extra=True)

        # Family suitability
        if FAMILY_PAT.search(raw) and ("uygun" in qn or "uygun mu" in qn or "family" in qn):
            idx = self.find_hotel_by_name(raw)
            if idx is None and st.last_hotel_idx is not None:
                idx = st.last_hotel_idx
            if idx is None:
                return "Hangi otel için soruyorsun? (Örn: “X Hotel aile için uygun mu” ya da listeden numara seç)"
            h = self.docs[idx]
            st.last_hotel_idx = idx
            fam = is_family_friendly(h)
            if fam is True:
                return f"Evet — veriye göre **{h.name}** aile/çocuk dostu görünüyor."
            return f"**{h.name}** için veride aile/çocuk uygunluğu net değil."

        # City selection after Antalya prompt OR direct district input
        city_norm = self.city_from_query(qn)
        if st.pending_province_norm == "antalya" and city_norm is None:
            city_norm = self.fuzzy_city(qn)

        # Recommendations / listing
        if RECO_PAT.search(raw) or city_norm is not None:
            if city_norm is None:
                return "Hangi ilçe/bölgede otel arıyorsun? (Örn: “Kemer”, “Belek”, “Manavgat”)"

            st.pending_province_norm = None
            st.last_city_norm = city_norm

            ids = self.hotels_in_city(city_norm)
            if not ids:
                return "Bu bölgede otel bulamadım. Başka bir ilçe/bölge dener misin?"

            st.last_list_ids = ids
            st.last_offset = 0

            city_disp = self.city_norm_to_display.get(city_norm, city_norm.title())
            page_text = self.fmt_list_page(ids, 0, st.last_page_size)
            return (
                f"{city_disp} için öneriler (ilk {st.last_page_size}):\n"
                f"{page_text}\n\n"
                "İpucu: “daha fazla” ile devam edebilirsin. Detay için numarayı yaz (örn: 3)."
            )

        # Hotel detail by name / follow-up detail
        if DETAIL_PAT.search(raw):
            idx = self.find_hotel_by_name(raw)
            if idx is None and st.last_hotel_idx is not None:
                idx = st.last_hotel_idx
            if idx is None:
                return "Hangi otel hakkında bilgi istersin? (Otel adını yazabilir veya listeden numara seçebilirsin.)"
            st.last_hotel_idx = idx
            return self.show_hotel_detail(idx)

        # Try hotel name anyway
        idx = self.find_hotel_by_name(raw)
        if idx is not None:
            st.last_hotel_idx = idx
            return self.show_hotel_detail(idx)

        return "Anladım 🙂 “Antalya” yazıp ilçe seçebilir veya direkt “Kemer”, “Belek” gibi bir bölge yazabilirsin."


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True, help="Prepared klasörü (hotel_kb_v2.jsonl bu klasörde olmalı)")
    ap.add_argument("--kb-file", default="hotel_kb_v2.jsonl", help="KB dosya adı (varsayılan: hotel_kb_v2.jsonl)")
    ap.add_argument("--page-size", type=int, default=5)
    args = ap.parse_args()

    kb_path = os.path.join(args.prepared_dir, args.kb_file)
    if not os.path.exists(kb_path):
        raise FileNotFoundError(f"KB bulunamadı: {kb_path}")

    docs = load_kb_jsonl(kb_path)
    chat = PreparedHotelChat(docs)
    st = SessionState(last_page_size=args.page_size)

    print("=" * 80)
    print("RAG CHAT TEST (prepared KB v4 - follow-ups + counts + continuous numbering + more details)")
    print("=" * 80)
    print(f"[INFO] kb={kb_path} loaded_docs={len(docs)} cities={len(chat.city_norms)}")
    print("İnteraktif mod: 'quit' / 'çık' ile çık")
    print("İpucu: “Antalya” → ilçe seç → listeden numara → “yorumları göster / havuz var mı / daha fazla detay”")
    print("=" * 80)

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
