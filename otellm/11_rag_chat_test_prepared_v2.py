# 11_rag_chat_test_prepared_v2.py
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
# Turkish amenity/tag translation (heuristic but practical)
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
    "bar lounge": "Bar",
    "bar/lunge": "Bar",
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
    "laundry service": "Çamaşırhane/çamaşır hizmeti",
    "shuttle bus service": "Transfer servisi",
    "kids activities": "Çocuk aktiviteleri",
    "kids club": "Çocuk kulübü",
    "family rooms": "Aile odaları",
    "wheelchair access": "Engelli erişimi",
    "suites": "Suit odalar",
    "refrigerator in room": "Odada buzdolabı",
}

WORD_TR = {
    "free": "ücretsiz",
    "wifi": "wi-fi",
    "internet": "internet",
    "pool": "havuz",
    "restaurant": "restoran",
    "bar": "bar",
    "breakfast": "kahvaltı",
    "fitness": "fitness",
    "gym": "spor",
    "spa": "spa",
    "sauna": "sauna",
    "beach": "plaj",
    "beachfront": "denize sıfır",
    "access": "erişim",
    "parking": "otopark",
    "room": "oda",
    "service": "servis",
    "air": "hava",
    "conditioning": "klima",
    "non": "sigara içilmeyen",
    "smoking": "sigara",
    "kids": "çocuk",
    "family": "aile",
    "activities": "aktiviteleri",
    "private": "özel",
    "wheelchair": "tekerlekli sandalye",
    "suite": "suit",
    "suites": "suit",
}

TAG_TR = {
    "kids_friendly": "Aile/çocuk dostu",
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

    n = _norm_phrase(raw)

    # direct phrase map
    if n in PHRASE_TR:
        return PHRASE_TR[n]

    # handle "Bar/Lounge" like patterns
    n2 = n.replace("/", " ").replace("-", " ")
    n2 = re.sub(r"\s+", " ", n2).strip()
    if n2 in PHRASE_TR:
        return PHRASE_TR[n2]

    # heuristic word-by-word
    toks = [t for t in n2.split() if t]
    out_words: List[str] = []
    for t in toks:
        out_words.append(WORD_TR.get(t, t))
    out = " ".join(out_words).strip()

    # make it look Turkish-ish
    out = out.replace("wi fi", "Wi-Fi").replace("wi-fi", "Wi-Fi")
    out = out.replace("ücretsiz", "Ücretsiz")
    out = out[:1].upper() + out[1:] if out else raw
    return out

def translate_list(items: List[str], limit: int = 14) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        tr = to_turkish_phrase(x)
        key = normalize_text(tr)
        if not tr or not key or key in seen:
            continue
        seen.add(key)
        out.append(tr)
        if len(out) >= limit:
            break
    return out

# ----------------------------
# Parsing prepared KB docs
# ----------------------------
RE_LINE = {
    "name": re.compile(r"(?im)^\s*(?:otel\s*ad[ıi]|hotel\s*name)\s*:\s*(.+?)\s*$"),
    "url": re.compile(r"(?im)^\s*(?:url|web\s*sitesi)\s*:\s*(.+?)\s*$"),
    "city": re.compile(r"(?im)^\s*(?:sehir|şehir|city)\s*:\s*(.+?)\s*$"),
    "address": re.compile(r"(?im)^\s*(?:adres|address)\s*:\s*(.+?)\s*$"),
    "rating": re.compile(r"(?im)^\s*(?:puan|rating)\s*:\s*([0-9]+(?:\.[0-9]+)?)"),
    "ranking": re.compile(r"(?im)^\s*(?:siralama|sıralama|ranking)\s*:\s*(.+?)\s*$"),
    "phone": re.compile(r"(?im)^\s*(?:tel|telefon|phone)\s*:\s*(.+?)\s*$"),
    "tags": re.compile(r"(?im)^\s*(?:etiketler|tags)\s*:\s*(.+?)\s*$"),
    "amenities": re.compile(r"(?im)^\s*(?:olanaklar|amenities|features)\s*:\s*(.+?)\s*$"),
    "langs": re.compile(r"(?im)^\s*(?:konusulan\s+diller|konuşulan\s+diller|languages)\s*.*?:\s*(.+?)\s*$"),
}

def _split_csvish(s: str) -> List[str]:
    if not s:
        return []
    parts = re.split(r"[,;|]\s*|\n+", s.strip())
    return [p.strip() for p in parts if p.strip()]

def _cleanup_city(city_raw: str) -> str:
    # examples: "Alanya, Turkiye" -> "Alanya"
    c = (city_raw or "").strip()
    if not c:
        return ""
    c = c.replace("Türkiye", "Turkiye")
    c = c.split(",")[0].strip()
    return c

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
    languages: List[str] = field(default_factory=list)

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

def parse_doc(obj: Dict[str, Any], fallback_id: int) -> HotelDoc:
    # 1) try structured fields
    name = (obj.get("name") or obj.get("hotel_name") or obj.get("title") or "").strip()
    city = (obj.get("city") or obj.get("district") or obj.get("region") or "").strip()
    address = (obj.get("address_string") or obj.get("address") or "").strip() if isinstance(obj.get("address"), str) else (obj.get("address_string") or "").strip()
    rating = _safe_float(obj.get("rating"))
    review_count = _safe_int(obj.get("review_count"))
    ranking = (obj.get("ranking_string") or obj.get("ranking") or "").strip()
    phone = (obj.get("phone") or "").strip()
    url = (obj.get("url") or "").strip()

    tags = obj.get("tags") if isinstance(obj.get("tags"), list) else []
    amenities = obj.get("amenities") if isinstance(obj.get("amenities"), list) else []
    languages = obj.get("languages") if isinstance(obj.get("languages"), list) else []

    # 2) parse from embedded text/context if needed
    text = ""
    for k in ("context", "text", "content", "document", "doc"):
        if isinstance(obj.get(k), str) and obj.get(k).strip():
            text = obj.get(k).strip()
            break

    if text:
        if not name:
            m = RE_LINE["name"].search(text)
            if m:
                name = m.group(1).strip()

        if not url:
            m = RE_LINE["url"].search(text)
            if m:
                url = m.group(1).strip()

        if not city:
            m = RE_LINE["city"].search(text)
            if m:
                city = _cleanup_city(m.group(1))

        if not address:
            m = RE_LINE["address"].search(text)
            if m:
                address = m.group(1).strip()

        if rating is None:
            m = RE_LINE["rating"].search(text)
            if m:
                rating = _safe_float(m.group(1))

        if review_count is None:
            # often rating line: "Puan: 4.3/5.0 (55 değerlendirme)"
            m = re.search(r"(?im)^\s*(?:puan|rating)\s*:\s*.*?\((\d+)\s*(?:değerlendirme|degerlendirme|yorum|reviews?)\)", text)
            if m:
                review_count = _safe_int(m.group(1))

        if not ranking:
            m = RE_LINE["ranking"].search(text)
            if m:
                ranking = m.group(1).strip()

        if not phone:
            m = RE_LINE["phone"].search(text)
            if m:
                phone = m.group(1).strip()

        if not tags:
            m = RE_LINE["tags"].search(text)
            if m:
                tags = _split_csvish(m.group(1))

        if not amenities:
            m = RE_LINE["amenities"].search(text)
            if m:
                amenities = _split_csvish(m.group(1))

        if not languages:
            m = RE_LINE["langs"].search(text)
            if m:
                languages = _split_csvish(m.group(1))

    doc_id = str(obj.get("location_id") or obj.get("id") or obj.get("doc_id") or fallback_id)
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
        languages=[l.strip() for l in languages if isinstance(l, str) and l.strip()],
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
# Chat / QA
# ----------------------------
ANTALYA_DISTRICT_HINTS = [
    "Muratpaşa", "Konyaaltı", "Kepez", "Lara", "Kundu",
    "Kemer", "Belek", "Serik",
    "Manavgat", "Side",
    "Alanya",
    "Kaş", "Kalkan",
    "Çıralı", "Olympos",
    "Kumluca", "Finike", "Demre",
]

GREET_PAT = re.compile(r"\b(merhaba|selam|naber|nasilsin|nasılsın|iyi misin|günaydın|iyi akşamlar|iyi geceler)\b", re.I)
MORE_PAT = re.compile(r"^\s*(daha(\s+fazla)?|devam|sonrak(i|ı))\s*$", re.I)

RECO_PAT = re.compile(r"\b(otel\s+oner|otel\s+öner|tavsiye|onerir\s+misin|önerir\s+misin|guzel\s+otel|en\s+iyi\s+otel)\b", re.I)
LIST_PAT = re.compile(r"\b(hangi\s+otel|listele|oteller)\b", re.I)
COUNT_PAT = re.compile(r"\b(kac\s+otel|kaç\s+otel)\b", re.I)

DETAIL_PAT = re.compile(r"\b(detay|hakkinda|hakkında|bilgi|adres|telefon|web|url|puan|siralama|sıralama|olanak|imkan|imkân)\b", re.I)

def is_number_selection(q: str) -> Optional[int]:
    q = q.strip()
    if re.fullmatch(r"\d{1,2}", q):
        try:
            return int(q)
        except Exception:
            return None
    return None

def city_from_query(q_norm: str, city_norms: set[str]) -> Optional[str]:
    # direct match
    if q_norm in city_norms:
        return q_norm

    # "muratpasada" -> muratpasa
    m = re.search(r"\b([a-z0-9]{3,})\s*(da|de|ta|te)\b", q_norm)
    if m:
        cand = m.group(1)
        if cand in city_norms:
            return cand

    # contains city token
    toks = q_norm.split()
    for t in toks:
        if t in city_norms:
            return t

    return None

def fmt_rating(r: Optional[float], rc: Optional[int]) -> str:
    if r is None:
        return "Puan: (veride yok)"
    if rc is not None:
        return f"Puan: {r:.1f}/5.0 ({rc} değerlendirme)"
    return f"Puan: {r:.1f}/5.0"

def score_for_sort(h: HotelDoc) -> Tuple[float, int]:
    r = h.rating or 0.0
    rc = h.review_count or 0
    penalty = 0.30 if rc < 30 else 0.0  # 1 yorumla 5.0 uçmasın
    return (r - penalty, rc)

def marketing_bits(h: HotelDoc) -> List[str]:
    tags_norm = {normalize_text(t) for t in h.tags}
    am_norm = {normalize_text(a) for a in h.amenities}

    bits: List[str] = []
    if "kids_friendly" in tags_norm or any("kids" in x for x in am_norm):
        bits.append("Aileler için uygun")
    if any("beach" in x or "beachfront" in x for x in am_norm) or "beachfront" in tags_norm:
        bits.append("Deniz tatili için ideal")
    if any("spa" in x or "sauna" in x or "hammam" in x for x in am_norm) or "spa" in tags_norm:
        bits.append("Dinlenme & wellness odaklı")
    if any("parking" in x for x in am_norm) or "parking" in tags_norm:
        bits.append("Araçla gelenler için rahat")
    return bits[:3]

@dataclass
class SessionState:
    last_city_norm: Optional[str] = None
    last_list_ids: List[int] = field(default_factory=list)
    last_offset: int = 0
    last_page_size: int = 5
    pending_province_norm: Optional[str] = None
    last_shown_page_ids: List[int] = field(default_factory=list)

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
                # keep the prettiest (first encountered)
                self.city_norm_to_display.setdefault(cn, d.city.strip())

    def find_hotel_by_name(self, q: str) -> Optional[int]:
        qn = normalize_text(q)
        if len(qn) < 3:
            return None

        # token containment
        toks = qn.split()
        hits: List[int] = []
        for idx, nn in self.name_index:
            if all(t in nn for t in toks):
                hits.append(idx)

        if hits:
            # pick by rating/reviews
            hits.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)
            return hits[0]

        # fuzzy fallback
        best = (-1, 0.0)
        for idx, nn in self.name_index:
            sc = similarity(qn, nn)
            if sc > best[1]:
                best = (idx, sc)
        return best[0] if best[1] >= 0.60 else None

    def list_districts_for_antalya(self) -> List[str]:
        # If KB has real cities, intersect with hints; else fallback to top cities by count
        present = []
        city_set = {normalize_text(self.city_norm_to_display[c]) for c in self.city_norms}
        for d in ANTALYA_DISTRICT_HINTS:
            if normalize_text(d) in city_set:
                present.append(d)

        if present:
            return present

        # fallback: top cities by hotel count (still useful even if not Antalya-only)
        counts: Dict[str, int] = {}
        for d in self.docs:
            cn = normalize_text(d.city)
            if not cn:
                continue
            counts[cn] = counts.get(cn, 0) + 1
        top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:12]
        return [self.city_norm_to_display[c] for c, _ in top if c in self.city_norm_to_display]

    def hotels_in_city(self, city_norm: str) -> List[int]:
        ids = []
        for i, d in enumerate(self.docs):
            if normalize_text(d.city) == city_norm:
                ids.append(i)
        # sort best first
        ids.sort(key=lambda i: score_for_sort(self.docs[i]), reverse=True)
        return ids

    def fmt_list_page(self, ids: List[int], offset: int, k: int) -> str:
        page = ids[offset: offset + k]
        if not page:
            return "Bu bölgede gösterecek başka otel kalmadı."
        lines = []
        for j, idx in enumerate(page, 1):
            h = self.docs[idx]
            city = h.city or "-"
            rating_txt = fmt_rating(h.rating, h.review_count)
            rank = f" | Sıralama: {h.ranking}" if h.ranking else ""
            lines.append(f"{j}. {h.name} — {city} — {rating_txt}{rank}")
        return "\n".join(lines), page

    def show_hotel_detail(self, idx: int) -> str:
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

        # translate amenities (Turkish)
        am_tr = translate_list(h.amenities, limit=12)
        if am_tr:
            lines.append("✨ Öne çıkan olanaklar: " + ", ".join(am_tr))

        # tags -> Turkish
        tags_tr = []
        for t in h.tags[:10]:
            tn = normalize_text(t)
            tags_tr.append(TAG_TR.get(tn, to_turkish_phrase(t.replace("_", " "))))
        tags_tr = [x for x in tags_tr if x]
        if tags_tr:
            lines.append("🧩 Özet etiketler: " + ", ".join(dict.fromkeys(tags_tr)))

        bits = marketing_bits(h)
        if bits:
            lines.append("💡 Kime uygun?: " + " • ".join(bits))

        if h.phone:
            lines.append(f"☎️ Telefon: {h.phone}")
        if h.url:
            lines.append(f"🔗 Link: {h.url}")

        return "\n".join(lines)

    def answer(self, q: str, st: SessionState) -> str:
        raw = q.strip()
        qn = normalize_text(raw)

        # greetings / smalltalk
        if GREET_PAT.search(raw):
            return "Merhaba! 🙂 Antalya’da hangi ilçe/bölgede ya da hangi otelde bilgi arıyorsun? (Örn: “Belek’te otel öner”, “Maxx Royal Belek puanı kaç?”)"

        # pagination: "daha fazla"
        if MORE_PAT.match(raw):
            if not st.last_list_ids:
                return "Önce bir bölge seçip otel listeleyelim 🙂 (Örn: “Belek’te otel öner”)"
            st.last_offset += st.last_page_size
            page_text, page_ids = self.fmt_list_page(st.last_list_ids, st.last_offset, st.last_page_size)
            st.last_shown_page_ids = page_ids
            return page_text

        # selecting hotel by number from last page
        sel = is_number_selection(raw)
        if sel is not None:
            if not st.last_shown_page_ids:
                return "Önce bir liste göstereyim, sonra 1-5 gibi bir sayı yazarak otel seçebilirsin."
            if 1 <= sel <= len(st.last_shown_page_ids):
                idx = st.last_shown_page_ids[sel - 1]
                return self.show_hotel_detail(idx)
            return f"Geçerli seçim aralığı: 1 - {len(st.last_shown_page_ids)}"

        # Antalya province-like behavior
        if qn == "antalya" or ("antalya" in qn and not any(x in qn for x in ["otel", "oner", "öner", "tavsiye"])):
            st.pending_province_norm = "antalya"
            districts = self.list_districts_for_antalya()
            if districts:
                return (
                    "Antalya için hangi ilçe/bölgede otel arıyorsun?\n"
                    "Seçenekler: " + ", ".join(districts) + "\n"
                    "Örn: “Muratpaşa’da otel öner” veya sadece “Belek” yaz."
                )
            return "Antalya için bölgeleri çıkaramadım. Bir ilçe/bölge yazar mısın? (Örn: Belek, Kemer, Lara, Manavgat)"

        # detect city/district
        city_norm = city_from_query(qn, self.city_norms)

        # If user previously asked Antalya and now typed just district name
        if st.pending_province_norm == "antalya" and (city_norm is not None or qn in {normalize_text(d) for d in ANTALYA_DISTRICT_HINTS}):
            # accept even if city_norm wasn't in set (maybe spelling), try map by closest
            if city_norm is None:
                # fuzzy match to existing city set
                best = ("", 0.0)
                for cn in self.city_norms:
                    sc = similarity(qn, cn)
                    if sc > best[1]:
                        best = (cn, sc)
                city_norm = best[0] if best[1] >= 0.60 else None

            if city_norm:
                st.last_city_norm = city_norm
                st.pending_province_norm = None  # resolved
                ids = self.hotels_in_city(city_norm)
                if not ids:
                    return "Bu bölgede otel bulamadım. Başka bir ilçe/bölge dener misin?"
                st.last_list_ids = ids
                st.last_offset = 0
                page_text, page_ids = self.fmt_list_page(ids, 0, st.last_page_size)
                st.last_shown_page_ids = page_ids
                return f"{self.city_norm_to_display.get(city_norm, city_norm).title()} için öneriler (ilk {st.last_page_size}):\n" + page_text + "\n\nİpucu: “daha fazla” yazabilir veya listeden “2” gibi sayı ile seçebilirsin."
            return "İlçe/bölgeyi anlayamadım. Örn: “Muratpaşa”, “Kemer”, “Belek”, “Manavgat”, “Lara”"

        # recommend/list/count flows
        if RECO_PAT.search(raw) or LIST_PAT.search(raw) or COUNT_PAT.search(raw) or (city_norm and "otel" in qn):
            # if user said "antalya'da otel öner" -> ask district
            if "antalya" in qn and city_norm == "antalya":
                st.pending_province_norm = "antalya"
                districts = self.list_districts_for_antalya()
                return (
                    "Antalya’da hangi ilçe/bölgede otel arıyorsun?\n"
                    "Seçenekler: " + ", ".join(districts) + "\n"
                    "Örn: “Kemer’de otel öner”"
                )

            if not city_norm:
                # not sure which district
                return "Hangi ilçe/bölgede otel arıyorsun? (Örn: “Belek’te otel öner”, “Alanya’da otelleri listele”)"

            ids = self.hotels_in_city(city_norm)
            if not ids:
                return "Bu bölgede otel bulamadım. Başka bir ilçe/bölge deneyebilir misin?"

            if COUNT_PAT.search(raw):
                return f"{self.city_norm_to_display.get(city_norm, city_norm).title()} bölgesinde veride **{len(ids)}** otel var."

            st.last_city_norm = city_norm
            st.last_list_ids = ids
            st.last_offset = 0
            page_text, page_ids = self.fmt_list_page(ids, 0, st.last_page_size)
            st.last_shown_page_ids = page_ids
            return f"{self.city_norm_to_display.get(city_norm, city_norm).title()} için öneriler (ilk {st.last_page_size}):\n" + page_text + "\n\nİpucu: “daha fazla” yazabilir veya listeden “3” yazarak otel detayını görebilirsin."

        # detail about a named hotel
        if DETAIL_PAT.search(raw):
            idx = self.find_hotel_by_name(raw)
            if idx is not None:
                return self.show_hotel_detail(idx)
            # if user has a list and asks detail without name, ask them to pick
            if st.last_shown_page_ids:
                return "Hangi oteli detaylı görmek istersin? Listeden 1-5 arası bir sayı yazabilirsin."
            return "Hangi otel hakkında bilgi istersin? Otelin adını yazabilir misin?"

        # last: try match hotel by name anyway
        idx = self.find_hotel_by_name(raw)
        if idx is not None:
            return self.show_hotel_detail(idx)

        # fallback
        return "Anladım 🙂 Hangi şehir/ilçe ya da otel? (Örn: “Antalya”, “Belek’te otel öner”, “Voyage Belek hakkında bilgi ver”)"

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
    print("RAG CHAT TEST (prepared KB - improved districts + pagination + TR amenities)")
    print("=" * 80)
    print(f"[INFO] kb={kb_path} loaded_docs={len(docs)} cities={len(chat.city_norms)}")
    print("İnteraktif mod: 'quit' / 'çık' ile çık")
    print("İpucu: Liste gördükten sonra 'daha fazla' yazabilirsin. Listeden '2' yazarak otel seçebilirsin.")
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
