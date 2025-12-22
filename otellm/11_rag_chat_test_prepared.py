# 11_rag_chat_test_prepared.py
# -*- coding: utf-8 -*-
"""
Prepared KB (hotel_kb_v2.jsonl) ile çalışan STABLE test/chat script'i.

Özellikler:
- "merhaba / nasılsın" gibi günlük konuşmaya kısa cevap verir.
- Kullanıcı "Antalya" derse: veri setinde bulunan Antalya ilçe/bölgelerini (Belek, Kemer...) seçenek olarak gösterir.
- Kullanıcı bir ilçe/bölge seçince: o bölgeden otel önerir, "daha fazla" ile sayfalamayı sürdürür.
- "3" gibi bir numara girince listedeki oteli seçer ve sonraki soruları o otele bağlar.
- Olanakları (amenities) mümkün olduğunca Türkçeleştirir.

Çalıştırma:
python 11_rag_chat_test_prepared.py --prepared-dir /mnt/c/Users/user/dev/hoteLLM/prepared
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


def safe_get(d: Any, *keys: str, default=None):
    cur = d
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


# ----------------------------
# Türkçe günlük konuşma
# ----------------------------

GREET_PAT = re.compile(r"\b(merhaba|selam|slm|hey|hi)\b", re.I)
HOWARE_PAT = re.compile(r"\b(nasilsin|naber|iyi misin|nap[ıi]yorsun)\b", re.I)
THANKS_PAT = re.compile(r"\b(tesekk(u|ü)r|saol|eyvallah)\b", re.I)
AGE_PAT = re.compile(r"\b(kac yas|yasindasin|ya[sş]ın)\b", re.I)

MORE_PAT = re.compile(r"^\s*(daha\s+fazla|devam|more)\s*$", re.I)
NUMSEL_PAT = re.compile(r"^\s*([0-9]{1,3})\s*$")


# ----------------------------
# Stopwords (otel adı temizliği)
# ----------------------------

STOPWORDS = {
    "bana", "bir", "otel", "otelde", "oteli", "otelin", "oteldeki",
    "lutfen", "lütfen", "acaba",
    "nasil", "nasıl", "ne", "nedir", "neydi", "demek", "mi", "mu", "mı", "mü",
    "var", "yok", "kac", "kaç", "nerede", "adres", "adresi", "adresini",
    "puan", "puani", "puanı", "rating",
    "hakkinda", "hakkında", "bilgi", "ver", "eder", "misin", "misiniz",
    "soyle", "söyle", "soyleyebilir", "söyleyebilir",
    "oner", "öner", "onerir", "önerir", "tavsiye",
    "icin", "için", "gibi", "ama", "ve", "ile", "de", "da", "ta", "te",
    "icinde", "içinde",
    "da", "de", "ta", "te"
}


def clean_for_entity_match(text: str) -> str:
    tn = normalize_text(text)
    toks = [t for t in tn.split() if t and t not in STOPWORDS]
    return " ".join(toks).strip()


# ----------------------------
# Amenities TR çeviri
# ----------------------------

AMENITY_TR = {
    "pool": "Havuz",
    "indoor pool": "Kapalı havuz",
    "outdoor pool": "Açık havuz",
    "heated pool": "Isıtmalı havuz",
    "infinity pool": "Sonsuzluk havuzu",
    "adult pool": "Yetişkin havuzu",
    "kids pool": "Çocuk havuzu",
    "water park": "Su parkı",
    "aqua park": "Aquapark",
    "waterslide": "Su kaydırağı",
    "beachfront": "Denize sıfır",
    "beach access": "Plaja erişim",
    "private beach": "Özel plaj",
    "restaurant": "Restoran",
    "bar lounge": "Bar / Lounge",
    "spa": "Spa",
    "sauna": "Sauna",
    "steam room": "Buhar odası",
    "hammam": "Hamam",
    "turkish bath": "Türk hamamı",
    "fitness center": "Fitness merkezi",
    "gym": "Spor salonu",
    "workout room": "Spor alanı",
    "wifi": "Wi‑Fi",
    "free wifi": "Ücretsiz Wi‑Fi",
    "internet": "İnternet",
    "free internet": "Ücretsiz internet",
    "room service": "Oda servisi",
    "airport transportation": "Havalimanı transferi",
    "free parking": "Ücretsiz otopark",
    "parking": "Otopark",
    "family rooms": "Aile odaları",
    "kids activities": "Çocuk aktiviteleri",
    "kids club": "Çocuk kulübü",
    "babysitting": "Bebek/çocuk bakımı",
    "non-smoking rooms": "Sigara içilmeyen odalar",
    "air conditioning": "Klima",
    "wheelchair access": "Engelli erişimine uygun",
    "accessible rooms": "Erişilebilir oda",
    "breakfast included": "Kahvaltı dahil",
    "breakfast buffet": "Açık büfe kahvaltı",
    "laundry service": "Çamaşırhane hizmeti",
    "dry cleaning": "Kuru temizleme",
    "meeting rooms": "Toplantı odaları",
    "business center": "İş merkezi",
    "conference facilities": "Konferans olanakları",
    "tennis court": "Tenis kortu",
    "golf course": "Golf sahası",
    "suites": "Suit odalar",
    "minibar": "Minibar",
    "safe": "Kasa",
    "flatscreen tv": "Düz ekran TV",
    "private balcony": "Özel balkon",
    "rooftop bar": "Teras bar",
    "rooftop terrace": "Teras",
}

AMENITY_MAP = {
    "havuz": ["pool", "indoor pool", "outdoor pool", "heated pool", "infinity pool", "adult pool", "kids pool", "water park", "aqua park", "waterslide"],
    "spa": ["spa", "sauna", "steam room", "hammam", "turkish bath"],
    "wifi": ["wifi", "free wifi", "internet", "free internet"],
    "internet": ["wifi", "free wifi", "internet", "free internet"],
    "fitness": ["fitness center", "gym", "workout room"],
    "sahil": ["beachfront", "beach access", "private beach", "beach"],
    "plaj": ["beachfront", "beach access", "private beach", "beach"],
    "otopark": ["free parking", "parking"],
    "kahvalti": ["breakfast included", "breakfast buffet"],
    "aile": ["family rooms", "kids activities", "kids club", "babysitting"],
}

AMENITY_QUERY_KEYWORDS = list(AMENITY_MAP.keys())


def amenity_key_from_question(q_norm: str) -> Optional[str]:
    for k in AMENITY_QUERY_KEYWORDS:
        if re.search(rf"\b{re.escape(k)}\b", q_norm):
            return k
    return None


def tr_amenity(a: str) -> str:
    an = normalize_text(a)
    an = an.replace("  ", " ").strip()
    return AMENITY_TR.get(an, a)


# ----------------------------
# KB alan çıkarımı (toleranslı)
# ----------------------------

CITY_KEYS = {"city", "town", "district", "borough", "locality"}
STATE_KEYS = {"state", "province", "region", "admin_area", "admin1"}


def _first_str(*vals: Any) -> str:
    for v in vals:
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def extract_address_string(obj: Dict[str, Any]) -> str:
    addr = obj.get("address")
    if isinstance(addr, dict):
        return _first_str(addr.get("address_string"), addr.get("formatted"), addr.get("full"))
    return _first_str(obj.get("address_string"), obj.get("address"))


def extract_city(obj: Dict[str, Any]) -> str:
    direct = _first_str(
        obj.get("city"),
        obj.get("district"),
        obj.get("town"),
        safe_get(obj, "address", "city", default=""),
        safe_get(obj, "address", "district", default=""),
        safe_get(obj, "address", "town", default=""),
        safe_get(obj, "location", "city", default=""),
    )
    if direct:
        return direct

    def walk(d: Any) -> str:
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(k, str) and k.lower() in CITY_KEYS and isinstance(v, str) and v.strip():
                    return v.strip()
            for v in d.values():
                got = walk(v)
                if got:
                    return got
        elif isinstance(d, list):
            for it in d:
                got = walk(it)
                if got:
                    return got
        return ""

    got = walk(obj)
    if got:
        return got

    addr = extract_address_string(obj)
    if not addr:
        return ""

    parts = [p.strip() for p in addr.split(",") if p.strip()]
    for p in reversed(parts):
        pn = p
        pn = re.sub(r"\b(turkiye|turkey|türkiye)\b", "", pn, flags=re.I)
        pn = re.sub(r"\b(antalya\s+province)\b", "", pn, flags=re.I)
        pn = re.sub(r"\b(il|ili|province|district)\b", "", pn, flags=re.I)
        pn = re.sub(r"[0-9]{3,}", "", pn)
        pn = re.sub(r"\s+", " ", pn).strip()
        if 3 <= len(pn) <= 25 and re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü]", pn):
            pn2 = pn.split(" ")[0].strip()
            if len(pn2) >= 3:
                return pn2
    return ""


def extract_state(obj: Dict[str, Any]) -> str:
    direct = _first_str(
        obj.get("state"),
        obj.get("province"),
        safe_get(obj, "address", "state", default=""),
        safe_get(obj, "address", "province", default=""),
        safe_get(obj, "location", "state", default=""),
    )
    if direct:
        return direct

    def walk(d: Any) -> str:
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(k, str) and k.lower() in STATE_KEYS and isinstance(v, str) and v.strip():
                    return v.strip()
            for v in d.values():
                got = walk(v)
                if got:
                    return got
        elif isinstance(d, list):
            for it in d:
                got = walk(it)
                if got:
                    return got
        return ""

    got = walk(obj)
    if got:
        return got

    addr = extract_address_string(obj)
    if "Antalya Province" in addr:
        return "Antalya Province"
    return ""


def extract_name(obj: Dict[str, Any]) -> str:
    return _first_str(obj.get("name"), obj.get("hotel_name"), obj.get("title"))


def extract_url(obj: Dict[str, Any]) -> str:
    return _first_str(obj.get("url"), obj.get("website"), obj.get("link"))


def extract_phone(obj: Dict[str, Any]) -> str:
    return _first_str(obj.get("phone"), safe_get(obj, "contact", "phone", default=""))


def extract_rating(obj: Dict[str, Any]) -> Optional[float]:
    r = obj.get("rating")
    try:
        return float(r) if r is not None else None
    except Exception:
        return None


def extract_review_count(obj: Dict[str, Any]) -> Optional[int]:
    rc = obj.get("review_count")
    try:
        return int(rc) if rc is not None else None
    except Exception:
        return None


def extract_ranking(obj: Dict[str, Any]) -> str:
    return _first_str(safe_get(obj, "ranking", "ranking_string", default=""), obj.get("ranking_string"))


def extract_amenities(obj: Dict[str, Any]) -> List[str]:
    am = obj.get("amenities") or obj.get("amenity") or obj.get("features")
    if isinstance(am, list):
        return [str(x).strip() for x in am if str(x).strip()]
    if isinstance(am, str):
        return [p.strip() for p in re.split(r"[,\n;|]+", am) if p.strip()]
    am2 = obj.get("top_amenities")
    if isinstance(am2, list):
        return [str(x).strip() for x in am2 if str(x).strip()]
    return []


def extract_reviews(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    rv = obj.get("reviews")
    return rv if isinstance(rv, list) else []


# ----------------------------
# Session state
# ----------------------------

@dataclass
class SessionState:
    last_city_norm: Optional[str] = None
    last_hotel_idx: Optional[int] = None
    last_list_indices: List[int] = field(default_factory=list)
    last_list_offset: int = 0
    last_page_size: int = 5
    last_shown: List[int] = field(default_factory=list)


# ----------------------------
# KB model
# ----------------------------

@dataclass
class HotelDoc:
    raw: Dict[str, Any]
    name: str
    name_norm: str
    city: str
    city_norm: str
    state: str
    state_norm: str
    url: str
    phone: str
    rating: Optional[float]
    review_count: Optional[int]
    ranking: str
    address: str
    amenities: List[str]
    amenities_norm_set: set[str]
    reviews: List[Dict[str, Any]]


class HotelKB:
    def __init__(self, docs: List[HotelDoc]):
        self.docs = docs
        self.name_index: List[Tuple[int, str]] = [(i, d.name_norm) for i, d in enumerate(docs) if d.name_norm]
        self.city_to_indices: Dict[str, List[int]] = {}
        self.city_display: Dict[str, str] = {}

        for i, d in enumerate(docs):
            if d.city_norm:
                self.city_to_indices.setdefault(d.city_norm, []).append(i)
                self.city_display.setdefault(d.city_norm, d.city or d.city_norm.title())

    @staticmethod
    def from_prepared(prepared_dir: str, kb_filename: str = "hotel_kb_v2.jsonl") -> "HotelKB":
        kb_path = os.path.join(prepared_dir, kb_filename)
        if not os.path.exists(kb_path):
            raise FileNotFoundError(f"KB dosyası bulunamadı: {kb_path}")

        docs: List[HotelDoc] = []
        with open(kb_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue

                name = extract_name(obj)
                if not name:
                    continue

                city = extract_city(obj)
                state = extract_state(obj)
                url = extract_url(obj)
                phone = extract_phone(obj)
                rating = extract_rating(obj)
                review_count = extract_review_count(obj)
                ranking = extract_ranking(obj)
                address = extract_address_string(obj)

                amenities = extract_amenities(obj)
                amenities_norm = {normalize_text(a) for a in amenities if normalize_text(a)}
                reviews = extract_reviews(obj)

                docs.append(HotelDoc(
                    raw=obj,
                    name=name,
                    name_norm=normalize_text(name),
                    city=city,
                    city_norm=normalize_text(city),
                    state=state,
                    state_norm=normalize_text(state),
                    url=url,
                    phone=phone,
                    rating=rating,
                    review_count=review_count,
                    ranking=ranking,
                    address=address,
                    amenities=amenities,
                    amenities_norm_set=amenities_norm,
                    reviews=reviews,
                ))

        return HotelKB(docs)

    def list_cities(self, only_antalya: bool = True) -> List[Tuple[str, int]]:
        items: List[Tuple[str, int]] = []
        for c_norm, idxs in self.city_to_indices.items():
            if not c_norm:
                continue
            if only_antalya:
                any_antalya = any(("antalya" in self.docs[i].state_norm) or ("antalya" in self.docs[i].city_norm) for i in idxs)
                if not any_antalya:
                    continue
            items.append((c_norm, len(idxs)))
        items.sort(key=lambda x: x[1], reverse=True)
        return items

    def city_exists(self, city_norm: str) -> bool:
        return city_norm in self.city_to_indices and bool(self.city_to_indices[city_norm])

    def find_city_in_text(self, q_norm: str) -> Optional[str]:
        for c_norm in self.city_to_indices.keys():
            if c_norm and re.search(rf"\b{re.escape(c_norm)}\b", q_norm):
                return c_norm
        m = re.search(r"\b([a-z]{3,})\s*(da|de|ta|te)\b", q_norm)
        if m:
            cand = m.group(1)
            if cand in self.city_to_indices:
                return cand
        return None

    def find_hotel_candidates(self, query: str) -> List[int]:
        q_raw = normalize_text(query)
        q_clean = clean_for_entity_match(query)
        queries = [q_raw] + ([q_clean] if q_clean and q_clean != q_raw else [])
        hits: set[int] = set()

        for qn in queries:
            if len(qn) < 3:
                continue
            q_tokens = qn.split()

            for idx, nn in self.name_index:
                if all(t in nn for t in q_tokens):
                    hits.add(idx)
            for idx, nn in self.name_index:
                if qn in nn:
                    hits.add(idx)

        return list(hits)

    def choose_best_candidate(self, cand_ids: List[int], state: SessionState) -> Optional[int]:
        if not cand_ids:
            return None
        if state.last_city_norm:
            same_city = [i for i in cand_ids if self.docs[i].city_norm == state.last_city_norm]
            if same_city:
                cand_ids = same_city
        if state.last_hotel_idx in cand_ids:
            return state.last_hotel_idx

        def score(i: int) -> Tuple[int, float]:
            d = self.docs[i]
            return (d.review_count or 0, d.rating or 0.0)

        return sorted(cand_ids, key=score, reverse=True)[0]

    def find_hotel(self, query: str, state: SessionState) -> Optional[int]:
        cand = self.find_hotel_candidates(query)
        if cand:
            return self.choose_best_candidate(cand, state)

        qn = clean_for_entity_match(query)
        if len(qn) < 3:
            return None

        best = (-1, 0.0)
        for idx, nn in self.name_index:
            sc = similarity(qn, nn)
            if sc > best[1]:
                best = (idx, sc)
        return best[0] if best[1] >= 0.58 else None

    def top_hotels(self, indices: List[int], n: int = 50) -> List[int]:
        def score(i: int) -> Tuple[float, int]:
            d = self.docs[i]
            r = d.rating or 0.0
            rc = d.review_count or 0
            penalty = 0.3 if rc < 30 else 0.0
            return (r - penalty, rc)
        return sorted(indices, key=score, reverse=True)[:n]

    def fmt_row(self, i: int) -> str:
        d = self.docs[i]
        rtxt = f"{d.rating:.1f}/5.0" if d.rating is not None else "puan yok"
        rctxt = f"{d.review_count} yorum" if d.review_count is not None else "yorum yok"
        return f"{d.name} — {d.city or '-'} — {rtxt} — {rctxt}"

    def fmt_short_profile(self, i: int) -> str:
        d = self.docs[i]
        lines = [f"**{d.name}**"]
        if d.rating is not None:
            if d.review_count is not None:
                lines.append(f"Puan: **{d.rating:.1f}/5.0** ({d.review_count} değerlendirme)")
            else:
                lines.append(f"Puan: **{d.rating:.1f}/5.0**")
        if d.ranking:
            lines.append(f"Sıralama: {d.ranking}")
        if d.address:
            lines.append(f"Adres: {d.address}")
        if d.phone:
            lines.append(f"Tel: {d.phone}")
        if d.url:
            lines.append(f"URL: {d.url}")

        am_tr = [tr_amenity(a) for a in d.amenities if a]
        seen = set()
        compact = []
        for a in am_tr:
            an = normalize_text(a)
            if an in seen:
                continue
            seen.add(an)
            compact.append(a)
            if len(compact) >= 8:
                break
        if compact:
            lines.append("Öne çıkan olanaklar: " + ", ".join(compact))
        return "\n".join(lines)

    def fmt_amenities(self, i: int, limit: int = 30) -> str:
        d = self.docs[i]
        if not d.amenities:
            return f"**{d.name}** için olanak bilgisi veride mevcut değil."
        am_tr = [tr_amenity(a) for a in d.amenities if a]
        seen = set()
        out = []
        for a in am_tr:
            an = normalize_text(a)
            if not an or an in seen:
                continue
            seen.add(an)
            out.append(a)
            if len(out) >= limit:
                break
        return f"**{d.name}** olanaklardan bazıları:\n- " + "\n- ".join(out)

    def fmt_amenity_check(self, i: int, amenity_key: str) -> str:
        d = self.docs[i]
        targets = [normalize_text(x) for x in AMENITY_MAP.get(amenity_key, [amenity_key])]
        found = [t for t in targets if t in d.amenities_norm_set]
        if found:
            related = []
            for a in d.amenities:
                an = normalize_text(a)
                if any(t == an for t in targets):
                    related.append(tr_amenity(a))
            related = related[:6]
            detail = f" (ör: {', '.join(related)})" if related else ""
            return f"Evet. **{d.name}** otelinde **{amenity_key}** bulunuyor{detail}."
        return f"Hayır. **{d.name}** otelinde **{amenity_key}** bilgisi veride yer almıyor."

    def reviews_sample(self, i: int, k: int = 2) -> str:
        d = self.docs[i]
        if not d.reviews:
            return f"**{d.name}** için yorum verisi veride mevcut değil."
        def key(x): return (x.get("published_date") or "")
        rv_sorted = sorted(d.reviews, key=key, reverse=True)[:k]
        out = []
        for r in rv_sorted:
            title = (r.get("title") or "").strip()
            rating = r.get("rating")
            text = re.sub(r"\s+", " ", (r.get("text") or "").strip())
            snippet = text[:320] + ("..." if len(text) > 320 else "")
            out.append(f"- ({rating}/5) {title}\n  {snippet}")
        return f"**{d.name}** için örnek yorumlar:\n" + "\n".join(out)


# Intent patterns
PAT_RECO = re.compile(r"\b(otel\s+oner|otel\s+öner|tavsiye|onerir\s+misin|önerir\s+misin)\b", re.I)
PAT_TOP = re.compile(r"\b(en\s+yuksek\s+puan|en\s+iyi|top\s*rated|highest)\b", re.I)
PAT_LIST = re.compile(r"\b(hangi\s+otel|otel\s+listele|oteller\s+neler)\b", re.I)
PAT_COUNT = re.compile(r"\b(kac\s+otel|kaç\s+otel)\b", re.I)

PAT_RATING = re.compile(r"\b(puan|rating)\b", re.I)
PAT_LOCATION = re.compile(r"\b(adres|nerede|konum)\b", re.I)
PAT_AM_LIST = re.compile(r"\b(olanak|imkan|imk[aâ]n|neler\s+var)\b", re.I)
PAT_REVIEW = re.compile(r"\b(yorum|degerlendirme|değerlendirme|review)\b", re.I)


def format_city_options(kb: HotelKB, only_antalya: bool = True, max_items: int = 20) -> str:
    items = kb.list_cities(only_antalya=only_antalya)
    if not items:
        items = kb.list_cities(only_antalya=False)
    if not items:
        return "Bu bilgi veride mevcut değil."
    chunks = []
    for c_norm, cnt in items[:max_items]:
        disp = kb.city_display.get(c_norm, c_norm.title())
        chunks.append(f"{disp} ({cnt})")
    return "- " + ", ".join(chunks)


def handle_more(kb: HotelKB, state: SessionState) -> str:
    if not state.last_list_indices:
        return "Önce bir liste oluşturalım 🙂 Örn: “Belek'te otel öner” veya “Kemer'de en iyi oteller”"
    start = state.last_list_offset
    end = start + state.last_page_size
    page = state.last_list_indices[start:end]
    if not page:
        return "Liste bitti 🙂 Başka bir ilçe/bölge denemek ister misin?"
    lines = []
    state.last_shown = []
    for j, idx in enumerate(page, 1):
        lines.append(f"{start + j}) {kb.fmt_row(idx)}")
        state.last_shown.append(idx)
    state.last_list_offset = end
    lines.append("\nİstersen 'daha fazla' yazıp listeyi uzatabilirsin. Ya da listeden numara yazarak otel seçebilirsin.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True, help=".../prepared klasörü")
    ap.add_argument("--kb-file", default="hotel_kb_v2.jsonl")
    ap.add_argument("--page-size", type=int, default=5)
    args = ap.parse_args()

    kb = HotelKB.from_prepared(args.prepared_dir, kb_filename=args.kb_file)
    state = SessionState(last_page_size=max(3, min(10, args.page_size)))

    cities_all = len(kb.city_to_indices)
    antalya_cities = len(kb.list_cities(only_antalya=True))

    print("=" * 80)
    print("RAG CHAT TEST (prepared KB - stable v2)")
    print("=" * 80)
    print("İnteraktif mod: 'quit' / 'çık' ile çık")
    print("İpucu: Liste gördükten sonra 'daha fazla' yazabilirsin. Ayrıca listeden '3' yazarak otel seçebilirsin.")
    print(f"[INFO] kb={os.path.join(args.prepared_dir, args.kb_file)} loaded_docs={len(kb.docs)} cities_total={cities_all} antalya_like_cities={antalya_cities}")
    print("=" * 80)

    while True:
        q = input("\n🔍 Sorunuz: ").strip()
        if not q:
            continue
        qn = normalize_text(q)

        if qn in {"quit", "cik", "çık", "exit"}:
            break

        if MORE_PAT.match(q):
            print("\n💬 CEVAP:")
            print(handle_more(kb, state))
            continue

        mnum = NUMSEL_PAT.match(q)
        if mnum and state.last_shown:
            n = int(mnum.group(1))
            if 1 <= n <= len(state.last_shown):
                chosen_idx = state.last_shown[n - 1]
                state.last_hotel_idx = chosen_idx
                d = kb.docs[chosen_idx]
                state.last_city_norm = d.city_norm or state.last_city_norm
                print("\n💬 CEVAP:")
                print(kb.fmt_short_profile(chosen_idx))
                continue

        # Chitchat
        if GREET_PAT.search(q) and len(qn.split()) <= 3:
            print("\n💬 CEVAP:")
            print("Merhaba! 🙂 Hangi ilçe/bölge ya da otel hakkında bilgi istersin? (Örn: “Belek'te otel öner”)")
            continue
        if HOWARE_PAT.search(q):
            print("\n💬 CEVAP:")
            print("İyiyim, teşekkürler 🙂 Sen nasılsın? Hangi otel/ilçe hakkında bilgi istersin?")
            continue
        if THANKS_PAT.search(q):
            print("\n💬 CEVAP:")
            print("Rica ederim 🙂 İstersen ilçe seçip otel önerebilirim. (Örn: “Kemer'de otel öner”)")
            continue
        if AGE_PAT.search(q):
            print("\n💬 CEVAP:")
            print("Yaşım yok 🙂 Ben bir yazılım asistanıyım. Otellerle ilgili soru sorabilirsin.")
            continue

        # Şehir/ilçe yakala
        city_norm = kb.find_city_in_text(qn)
        if city_norm:
            state.last_city_norm = city_norm

        if qn == "antalya" or re.fullmatch(r"antalya\s*(da|de)?", qn):
            opts = format_city_options(kb, only_antalya=True, max_items=20)
            print("\n💬 CEVAP:")
            print("Antalya için veride bulunan ilçe/bölgelerden birini seçer misin?\n" + opts +
                  "\nÖrn: “Muratpaşa'da otel öner” veya “Belek'te en iyi oteller”")
            continue

        if PAT_RECO.search(qn) or PAT_TOP.search(qn) or PAT_LIST.search(qn) or PAT_COUNT.search(qn):
            scope = city_norm or state.last_city_norm
            if not scope:
                opts = format_city_options(kb, only_antalya=True, max_items=20)
                print("\n💬 CEVAP:")
                print("Hangi ilçe/bölgede otel arıyorsun? Şunlardan birini seçebilirsin:\n" + opts +
                      "\nÖrn: “Belek'te otel öner”")
                continue

            if not kb.city_exists(scope):
                opts = format_city_options(kb, only_antalya=True, max_items=20)
                print("\n💬 CEVAP:")
                print("Bu bilgi veride mevcut değil. Veri setindeki bölgelerden birini seçebilirsin:\n" + opts)
                continue

            indices = kb.city_to_indices.get(scope, [])
            disp = kb.city_display.get(scope, scope.title())

            if PAT_COUNT.search(qn):
                print("\n💬 CEVAP:")
                print(f"Veri setinde **{disp}** bölgesinde **{len(indices)}** otel bulunmaktadır.")
                continue

            top_indices = kb.top_hotels(indices, n=50)
            state.last_list_indices = top_indices
            state.last_list_offset = 0

            print("\n💬 CEVAP:")
            print(f"{disp} için öne çıkan oteller (ilk {state.last_page_size}):")
            print(handle_more(kb, state))
            continue

        # Otel yakala
        hotel_idx = kb.find_hotel(q, state)
        if hotel_idx is None and state.last_hotel_idx is not None:
            if PAT_LOCATION.search(qn) or PAT_RATING.search(qn) or PAT_AM_LIST.search(qn) or PAT_REVIEW.search(qn) or amenity_key_from_question(qn):
                hotel_idx = state.last_hotel_idx

        if hotel_idx is not None:
            state.last_hotel_idx = hotel_idx
            d = kb.docs[hotel_idx]
            if d.city_norm:
                state.last_city_norm = d.city_norm

            akey = amenity_key_from_question(qn)
            if akey and ("var mi" in qn or "var mı" in q.lower() or re.search(r"\bmevcut\b", qn)):
                print("\n💬 CEVAP:")
                print(kb.fmt_amenity_check(hotel_idx, akey))
                continue

            if PAT_AM_LIST.search(qn):
                print("\n💬 CEVAP:")
                print(kb.fmt_amenities(hotel_idx, limit=30))
                continue

            if PAT_RATING.search(qn):
                print("\n💬 CEVAP:")
                if d.rating is None:
                    print(f"**{d.name}** için puan bilgisi veride mevcut değil.")
                else:
                    if d.review_count is not None:
                        print(f"**{d.name}** puanı: **{d.rating:.1f}/5.0** ({d.review_count} değerlendirme)")
                    else:
                        print(f"**{d.name}** puanı: **{d.rating:.1f}/5.0**")
                continue

            if PAT_LOCATION.search(qn):
                print("\n💬 CEVAP:")
                lines = [f"Adres: {d.address}" if d.address else "Adres: Bu bilgi veride mevcut değil."]
                if d.city:
                    lines.append(f"Şehir/İlçe: {d.city}")
                if d.state:
                    lines.append(f"İl/Region: {d.state}")
                print("\n".join(lines))
                continue

            if PAT_REVIEW.search(qn):
                print("\n💬 CEVAP:")
                print(kb.reviews_sample(hotel_idx, k=2))
                continue

            print("\n💬 CEVAP:")
            print(kb.fmt_short_profile(hotel_idx))
            continue

        print("\n💬 CEVAP:")
        print("Bu mod yalnızca veri setindeki **oteller** hakkında yardımcı olabilir.\n"
              "İstersen önce ilçe seçelim 🙂 (Örn: “Antalya”, “Belek'te otel öner”, “Kemer'de en iyi oteller”)")

if __name__ == "__main__":
    main()
