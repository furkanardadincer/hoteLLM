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

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ============================================================
# Project paths (requested)
# ============================================================
HOTELS_JSON_DIR = r"/mnt/c/Users/user/dev/hoteLLM/tripadvisor_hotels/detailed_hotels"
PEFT_MODEL_PATH = r"/mnt/c/Users/user/dev/hoteLLM/hotel_llm_model_llama"
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


# ----------------------------
# Text normalization utilities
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
# Stopwords / query cleaning
# ----------------------------

STOPWORDS = {
    "bana", "bir", "otel", "otelde", "oteli", "otelin", "oteldeki", "otelde",
    "lutfen", "lütfen", "acaba",
    "nasil", "nasıl", "ne", "nedir", "neydi", "demek", "mi", "mu", "mı", "mü",
    "var", "yok", "kac", "kaç", "nerede", "adres", "adresi", "adresini",
    "puan", "puani", "puanı", "rating",
    "hakkinda", "hakkında", "bilgi", "ver", "eder", "misin", "misiniz",
    "soyle", "söyle", "soyleyebilir", "söyleyebilir", "tekrar", "bir", "daha",
    "oner", "öner", "onerir", "önerir", "tavsiye", "recommend",
    "icin", "için", "gibi", "ama", "ve", "ile", "de", "da", "ta", "te",
    "icinde", "içinde"
}


def clean_for_entity_match(text: str) -> str:
    tn = normalize_text(text)
    toks = [t for t in tn.split() if t and t not in STOPWORDS]
    return " ".join(toks).strip()


def extract_hotel_name_from_query(text: str) -> str:
    """Extract potential hotel name from Turkish queries with locative cases"""
    text_norm = normalize_text(text)
    
    # Remove common question patterns
    text_norm = re.sub(r'\b(hakkinda|icin|ait|dair|bilgi|ver|soyle|anlat|goster)\b', '', text_norm)
    
    # Handle locative suffixes: "oli otelinde" -> "oli otel"
    # Turkish locative: -de/-da/-te/-ta (in/at), -den/-dan/-ten/-tan (from)
    text_norm = re.sub(r'\b(\w+)(de|da|te|ta|den|dan|ten|tan|deki|daki|teki|taki|nin|in|un|nun)\b', r'\1', text_norm)
    
    # Clean up
    text_norm = re.sub(r'\s+', ' ', text_norm).strip()
    
    return text_norm


# ----------------------------
# Data extraction helpers
# ----------------------------

def safe_get(d: Dict[str, Any], *keys: str, default=None):
    cur: Any = d
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def hotel_name(h: Dict[str, Any]) -> str:
    return str(h.get("name") or h.get("hotel_name") or "").strip()


def hotel_city(h: Dict[str, Any]) -> str:
    city = safe_get(h, "address", "city", default=None)
    if not city:
        city = h.get("city") or ""
    return str(city or "").strip()


def hotel_address_string(h: Dict[str, Any]) -> str:
    addr = h.get("address")
    if isinstance(addr, dict):
        s = addr.get("address_string")
        if s:
            return str(s).strip()
        parts = [addr.get("street1"), addr.get("street2"), addr.get("city"),
                 addr.get("state"), addr.get("postalcode"), addr.get("country")]
        parts = [p for p in parts if p]
        return ", ".join(map(str, parts)).strip()
    if isinstance(addr, str):
        return addr.strip()
    return str(h.get("address_string") or "").strip()


def hotel_country(h: Dict[str, Any]) -> str:
    country = safe_get(h, "address", "country", default=None)
    if not country:
        country = h.get("country") or ""
    return str(country or "").strip()


def hotel_rating(h: Dict[str, Any]) -> Optional[float]:
    r = h.get("rating")
    try:
        return float(r) if r is not None else None
    except Exception:
        return None


def hotel_review_count(h: Dict[str, Any]) -> Optional[int]:
    rc = h.get("review_count")
    try:
        return int(rc) if rc is not None else None
    except Exception:
        return None


def hotel_phone(h: Dict[str, Any]) -> str:
    return str(h.get("phone") or "").strip()


def hotel_url(h: Dict[str, Any]) -> str:
    return str(h.get("url") or "").strip()


def hotel_ranking_string(h: Dict[str, Any]) -> str:
    return str(safe_get(h, "ranking", "ranking_string", default="") or "").strip()


def hotel_amenities_list(h: Dict[str, Any]) -> List[str]:
    am = h.get("amenities") or h.get("amenity") or h.get("features")
    if isinstance(am, list):
        return [str(x) for x in am if x]
    if isinstance(am, str):
        return [x.strip() for x in re.split(r"[,\n;|]+", am) if x.strip()]
    return []


def hotel_amenities_set(h: Dict[str, Any]) -> set[str]:
    return {normalize_text(x) for x in hotel_amenities_list(h) if normalize_text(x)}


def hotel_reviews(h: Dict[str, Any]) -> List[Dict[str, Any]]:
    rv = h.get("reviews")
    return rv if isinstance(rv, list) else []


def hotel_subratings(h: Dict[str, Any]) -> Dict[str, Any]:
    sr = h.get("subratings")
    return sr if isinstance(sr, dict) else {}


# ----------------------------
# Intent detection
# ----------------------------

AMENITY_MAP = {
    "havuz": ["pool", "indoor pool", "outdoor pool", "heated pool", "adult pool", "kids pool", "water park", "aqua park", "waterslide"],
    "pool":  ["pool", "indoor pool", "outdoor pool", "heated pool", "adult pool", "kids pool", "water park", "aqua park", "waterslide"],
    "fitness": ["fitness center", "gym", "fitness", "workout room", "health club"],
    "wifi": ["wifi", "free wifi", "internet", "free internet"],
    "spa": ["spa", "sauna", "steam room", "hammam", "turkish bath"],
    "sahil": ["beachfront", "beach access", "private beach", "private beaches", "beach"],
    "aile": ["family rooms", "kids activities", "kids club", "babysitting"],
}

GLOSSARY = {
    "pool": "Pool, otellerde bulunan **yüzme havuzu** anlamına gelir.",
    "wifi": "Wi-Fi, **kablosuz internet** demektir.",
    "internet": "Internet, **online erişim** demektir (otellerde genelde Wi-Fi).",
}

INTENT_PATTERNS = {
    "COUNT_CITY": re.compile(r"\b(kac)\s+otel\b|\bhotel\s+sayis\w*\b", re.I),
    # FIX: "belekteki oteller" gibi varyasyonları da yakala
    "LIST_CITY": re.compile(r"\bhangi\s+otel\w*\b|\botel\w*\s+neler\b|\blistele\b|\b\w+(de|da|te|ta)ki\s+otel", re.I),

    "TOP_LIST": re.compile(r"\ben\s+yuksek\s+puanl\w*\b|\btop\s+rated\b|\bhighest\s+rated\b", re.I),
    "BEST": re.compile(r"\bhangisi\b.*\ben\s+iyi\w*\b|\bdegerlendirmelere\s+gore\b.*\biyi\w*\b", re.I),

    "CONTACT": re.compile(r"\btelefon\w*\b|\btel\w*\b|\biletisim\w*\b|\bweb\s+site\w*\b|\burl\w*\b", re.I),
    "AMENITY_CHECK": re.compile(r"\bvar\s+mi\b|\bmevcut\s+mu\b", re.I),
    "AMENITY_LIST": re.compile(r"\b(olanak|imkan)\w*\b|\bneler\s+var\b", re.I),

    "LOCATION": re.compile(r"\bnerede\w*\b|\badres\w*\b", re.I),
    "RATING": re.compile(r"\bpuan\w*\b|\brating\w*\b", re.I),

    "RECOMMEND": re.compile(r"\boner\w*\b|\btavsiye\w*\b|\bner(e|eye)\s+gidebil\w*\b|\bguzel\s+bir\s+otel\b", re.I),
    "ANOTHER": re.compile(r"\bbaska\s+bir\b|\bbir\s+baska\b", re.I),

    "REVIEWS": re.compile(r"\byorum\w*\b|\bdegerlendirme\w*\b|\breview\w*\b", re.I),
    "ROOMS": re.compile(r"\bodalar\w*\b|\broom\w*\b|\buyku\b|\bsleep\b", re.I),
    "LANG": re.compile(r"\byabanci\s+dil\b|\bingilizce\b|\bgerman\b|\brussian\b|\bfrench\b|\benglish\b", re.I),

    "COMPARE": re.compile(r"\byoksa\b|\bvs\b|\bkarsilastir\b|\bdaha\s+iyi\b", re.I),
}

LANG_KEYS = {"english", "german", "russian", "turkish", "french", "arabic"}


def detect_glossary(text_norm: str) -> Optional[str]:
    if "ne demek" in text_norm or "nedir" in text_norm:
        for k in GLOSSARY.keys():
            if re.search(rf"\b{k}\b", text_norm):
                return k
    return None


def extract_requested_amenity(text_norm: str) -> Optional[str]:
    for k in AMENITY_MAP.keys():
        if re.search(rf"\b{k}\b", text_norm):
            return k
    return None


def is_chitchat_or_math(text_norm: str) -> bool:
    if re.fullmatch(r"[0-9\s\+\-\*\/x×=]+", text_norm):
        return True
    if "kac yapar" in text_norm or "senin adin ne" in text_norm:
        return True
    return False


# ----------------------------
# LLM Model Loader
# ----------------------------

class LLMModel:
    """Fine-tuned model wrapper for RAG generation"""
    
    def __init__(self, base_model: str, peft_path: str, device: str = "auto"):
        print(f"🔄 Loading base model: {base_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"🔄 Loading fine-tuned adapter from: {peft_path}")
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map=device,
            trust_remote_code=True
        )
        self.model = PeftModel.from_pretrained(base, peft_path)
        self.model.eval()
        print("✅ Model loaded successfully!")
    
    def generate_answer(self, context: str, question: str, max_new_tokens: int = 256) -> str:
        """Generate answer using RAG context"""
        prompt = f"""Aşağıdaki otel bilgilerini kullanarak soruya Türkçe cevap ver.

Otel Bilgileri:
{context}

Soru: {question}

Cevap:"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the answer part
        if "Cevap:" in response:
            response = response.split("Cevap:")[-1].strip()
        
        return response


# ----------------------------
# Session + QA engine
# ----------------------------

@dataclass
class SessionState:
    last_hotel_id: Optional[int] = None
    last_city_norm: Optional[str] = None
    last_reco_ids: List[int] = field(default_factory=list)


@dataclass
class HotelQA:
    hotels: List[Dict[str, Any]]
    llm: Optional[LLMModel] = None
    use_llm: bool = False
    name_index: List[Tuple[int, str]] = field(default_factory=list)
    city_set: set[str] = field(default_factory=set)

    def __post_init__(self):
        self.name_index = []
        for i, h in enumerate(self.hotels):
            n = normalize_text(hotel_name(h))
            if n:
                self.name_index.append((i, n))
        self.city_set = {normalize_text(hotel_city(h)) for h in self.hotels if hotel_city(h)}
        self.city_set.discard("")

    # ---------- RAG Context Builder ----------
    def build_context(self, hotel_ids: List[int], max_hotels: int = 5) -> str:
        """Build context for LLM from hotel data"""
        context_parts = []
        for idx in hotel_ids[:max_hotels]:
            h = self.hotels[idx]
            context = f"""Otel Adı: {hotel_name(h)}
Şehir: {hotel_city(h)}
Puan: {hotel_rating(h)}/5.0 ({hotel_review_count(h)} değerlendirme)
Adres: {hotel_address_string(h)}
Sıralama: {hotel_ranking_string(h)}
Olanaklar: {', '.join(hotel_amenities_list(h)[:15])}
"""
            # Add subratings if available
            sr = self.subrating_summary(h)
            if sr:
                context += f"Alt Puanlar: {', '.join(sr[:5])}\n"
            
            context_parts.append(context)
        
        return "\n---\n".join(context_parts)

    # ---------- entity ----------
    def find_hotel_candidates(self, query: str) -> List[int]:
        qn_raw = normalize_text(query)
        qn_clean = clean_for_entity_match(query)
        qn_extracted = extract_hotel_name_from_query(query)

        # Multiple query variations to try
        queries = [qn_raw]
        if qn_clean and qn_clean != qn_raw:
            queries.append(qn_clean)
        if qn_extracted and qn_extracted not in queries:
            queries.append(qn_extracted)

        hits: set[int] = set()

        for qn in queries:
            if len(qn) < 3:
                continue

            # 1. Exact token containment (strongest)
            q_tokens = qn.split()
            for idx, nn in self.name_index:
                # All query tokens must be in hotel name
                if all(t in nn for t in q_tokens):
                    hits.add(idx)

            # 2. Partial matching for short hotel names
            # "oli otel" should match "oli hotel and suites"
            if len(q_tokens) >= 2:
                # Try matching first N tokens
                for idx, nn in self.name_index:
                    nn_tokens = nn.split()
                    # Check if first tokens match
                    if len(nn_tokens) >= len(q_tokens):
                        if all(q_tokens[i] in nn_tokens[:len(q_tokens)+3] for i in range(len(q_tokens))):
                            hits.add(idx)

            # 3. Substring match (medium strength)
            for idx, nn in self.name_index:
                if qn in nn:
                    hits.add(idx)
            
            # 4. Core name matching (remove common hotel words)
            # "oli otel" -> "oli", match with names starting with "oli"
            core_query = re.sub(r'\b(hotel|otel|resort|spa|suite|suites|apart|club|beach)\b', '', qn).strip()
            if core_query and len(core_query) >= 3:
                for idx, nn in self.name_index:
                    core_name = re.sub(r'\b(hotel|otel|resort|spa|suite|suites|apart|club|beach|and)\b', '', nn).strip()
                    if core_query in core_name or core_name.startswith(core_query):
                        hits.add(idx)

        return list(hits)

    def choose_best_candidate(self, cand_ids: List[int], state: SessionState) -> Optional[int]:
        if not cand_ids:
            return None

        # Prefer same city as context
        if state.last_city_norm:
            same_city = [i for i in cand_ids if normalize_text(hotel_city(self.hotels[i])) == state.last_city_norm]
            if same_city:
                cand_ids = same_city

        # Prefer last referenced chain
        if state.last_hotel_id in cand_ids:
            return state.last_hotel_id

        # Otherwise: pick by review_count then rating
        def score(i: int) -> Tuple[int, float]:
            h = self.hotels[i]
            return (hotel_review_count(h) or 0, hotel_rating(h) or 0.0)

        return sorted(cand_ids, key=score, reverse=True)[0]

    def find_hotel(self, query: str, state: SessionState) -> Optional[int]:
        cand = self.find_hotel_candidates(query)
        if cand:
            return self.choose_best_candidate(cand, state)

        # Fallback: fuzzy matching with multiple strategies
        qn_raw = normalize_text(query)
        qn_clean = clean_for_entity_match(query)
        qn_extracted = extract_hotel_name_from_query(query)
        
        queries_to_try = [q for q in [qn_extracted, qn_clean, qn_raw] if q and len(q) >= 3]
        
        best_overall = (-1, 0.0)
        
        for qn in queries_to_try:
            # Standard fuzzy matching
            for idx, nn in self.name_index:
                sc = similarity(qn, nn)
                if sc > best_overall[1]:
                    best_overall = (idx, sc)
            
            # Core name fuzzy matching (remove hotel-related words)
            core_query = re.sub(r'\b(hotel|otel|resort|spa|suite|suites|apart|club|beach)\b', '', qn).strip()
            if core_query and len(core_query) >= 3:
                for idx, nn in self.name_index:
                    core_name = re.sub(r'\b(hotel|otel|resort|spa|suite|suites|apart|club|beach|and)\b', '', nn).strip()
                    sc = similarity(core_query, core_name)
                    if sc > best_overall[1]:
                        best_overall = (idx, sc)
        
        # Lower threshold for better recall
        return best_overall[0] if best_overall[1] >= 0.50 else None

    # ---------- city ----------
    def find_city_in_text(self, text_norm: str) -> Optional[str]:
        # 1) explicit known city mention
        for c in self.city_set:
            if re.search(rf"\b{re.escape(c)}\b", text_norm):
                return c

        # 2) FIX: locative suffix pattern - "belekteki", "alanyada", etc.
        # Match city name with Turkish locative suffixes
        m = re.search(r"\b([a-z]{3,})(de|da|te|ta|deki|daki|teki|taki)\b", text_norm)
        if m:
            cand = m.group(1)
            if cand in self.city_set:
                return cand
        
        return None

    def hotels_in_city(self, city_norm: str) -> List[Dict[str, Any]]:
        return [h for h in self.hotels if normalize_text(hotel_city(h)) == city_norm]

    def top_hotels(self, candidates: List[Dict[str, Any]], n: int = 10) -> List[Dict[str, Any]]:
        def score(h: Dict[str, Any]) -> Tuple[float, int]:
            r = hotel_rating(h) or 0.0
            rc = hotel_review_count(h) or 0
            penalty = 0.3 if rc < 30 else 0.0
            return (r - penalty, rc)
        return sorted(candidates, key=score, reverse=True)[:n]

    # ---------- format helpers ----------
    def fmt_hotel_row(self, h: Dict[str, Any]) -> str:
        r = hotel_rating(h)
        rc = hotel_review_count(h)
        rank = hotel_ranking_string(h)
        rtxt = f"{r:.1f}/5.0" if r is not None else "puan yok"
        rctxt = f"{rc} değerlendirme" if rc is not None else "değerlendirme yok"
        extra = f" — {rank}" if rank else ""
        return f"{hotel_name(h)} – {hotel_city(h)} – {rtxt} ({rctxt}){extra}"

    def extract_languages(self, h: Dict[str, Any]) -> List[str]:
        am = hotel_amenities_set(h)
        langs = []
        for lk in LANG_KEYS:
            if lk in am:
                langs.append(lk.capitalize())
        return langs

    def subrating_summary(self, h: Dict[str, Any]) -> List[str]:
        sr = hotel_subratings(h)
        if not sr:
            return []
        out = []
        for _, obj in sr.items():
            try:
                name = obj.get("localized_name") or obj.get("name")
                val = obj.get("value")
                if name and val:
                    out.append(f"{name}: {val}/5.0")
            except Exception:
                continue
        return out

    def reviews_sample(self, h: Dict[str, Any], k: int = 2) -> List[str]:
        rv = hotel_reviews(h)
        if not rv:
            return []
        def key(x): return x.get("published_date") or ""
        rv_sorted = sorted(rv, key=key, reverse=True)[:k]
        out = []
        for r in rv_sorted:
            title = (r.get("title") or "").strip()
            rating = r.get("rating")
            text = (r.get("text") or "").strip()
            text = re.sub(r"\s+", " ", text)
            snippet = text[:320] + ("..." if len(text) > 320 else "")
            out.append(f"- ({rating}/5) {title}\n  {snippet}")
        return out

    # ----------------------------
    # Answer with RAG support
    # ----------------------------
    def answer(self, question: str, state: Optional[SessionState] = None) -> str:
        state = state or SessionState()
        q = question.strip()
        qn = normalize_text(q)

        gl = detect_glossary(qn)
        if gl:
            return GLOSSARY.get(gl, "Bu terim için sözlük kaydı yok.")

        if is_chitchat_or_math(qn):
            return "Bu mod sadece veri setindeki **oteller** hakkında cevap verebilir. Lütfen otelle ilgili soru sor."

        # City memory - FIX: better detection
        city_norm = self.find_city_in_text(qn)
        if city_norm:
            state.last_city_norm = city_norm

        # Compare intent
        if INTENT_PATTERNS["COMPARE"].search(qn) and ("yoksa" in qn or " vs " in f" {qn} "):
            parts = re.split(r"\byoksa\b|\bvs\b", q, maxsplit=1, flags=re.I)
            if len(parts) >= 2:
                left, right = parts[0].strip(), parts[1].strip()
                i1 = self.find_hotel(left, state)
                i2 = self.find_hotel(right, state)
                if i1 is not None and i2 is not None:
                    h1, h2 = self.hotels[i1], self.hotels[i2]
                    state.last_hotel_id = i1

                    # Use LLM for comparison if available
                    if self.use_llm and self.llm:
                        context = self.build_context([i1, i2])
                        return self.llm.generate_answer(context, question)

                    def core(h):
                        return (hotel_rating(h) or 0.0, hotel_review_count(h) or 0, hotel_ranking_string(h))

                    r1, c1, rk1 = core(h1)
                    r2, c2, rk2 = core(h2)

                    lines = ["Karşılaştırma:"]
                    lines.append(f"1) {hotel_name(h1)} — {r1:.1f}/5 ({c1} yorum) {('— ' + rk1) if rk1 else ''}")
                    lines.append(f"2) {hotel_name(h2)} — {r2:.1f}/5 ({c2} yorum) {('— ' + rk2) if rk2 else ''}")

                    sr1 = self.subrating_summary(h1)
                    sr2 = self.subrating_summary(h2)
                    if sr1:
                        lines.append(f"\n{hotel_name(h1)} alt puanlar: " + " | ".join(sr1[:5]))
                    if sr2:
                        lines.append(f"{hotel_name(h2)} alt puanlar: " + " | ".join(sr2[:5]))

                    winner = h1 if (r1, c1) >= (r2, c2) else h2
                    lines.append(f"\nGenel olarak (puan+yorum sayısı bazında) daha iyi görünen: **{hotel_name(winner)}**")
                    return "\n".join(lines)

        # Entity
        hotel_idx = self.find_hotel(q, state)

        # Follow-up: use last hotel
        if hotel_idx is None and state.last_hotel_id is not None:
            if any(p.search(qn) for p in [
                INTENT_PATTERNS["LOCATION"], INTENT_PATTERNS["RATING"], INTENT_PATTERNS["CONTACT"],
                INTENT_PATTERNS["AMENITY_CHECK"], INTENT_PATTERNS["AMENITY_LIST"],
                INTENT_PATTERNS["REVIEWS"], INTENT_PATTERNS["ROOMS"], INTENT_PATTERNS["LANG"],
            ]) or "tekrar" in qn or "bir daha" in qn:
                hotel_idx = state.last_hotel_id

        amenity_key = extract_requested_amenity(qn)

        # TOP LIST
        if INTENT_PATTERNS["TOP_LIST"].search(qn):
            scope_city = city_norm or state.last_city_norm
            candidates = self.hotels_in_city(scope_city) if scope_city else self.hotels
            if not candidates:
                return "Kriterlere uyan otel bulamadım."

            topn = self.top_hotels(candidates, n=10)
            
            # Use LLM for better formatting if available
            if self.use_llm and self.llm:
                hotel_ids = [self.hotels.index(h) for h in topn]
                context = self.build_context(hotel_ids)
                return self.llm.generate_answer(context, question)
            
            title = f"En yüksek puanlı oteller (Top 10) — {scope_city.title()}" if scope_city else "En yüksek puanlı oteller (Top 10)"
            lines = [title + ":"]
            for i, h in enumerate(topn, 1):
                lines.append(f"{i}. {self.fmt_hotel_row(h)}")
            state.last_hotel_id = self.hotels.index(topn[0])
            return "\n".join(lines)

        # BEST
        if INTENT_PATTERNS["BEST"].search(qn):
            scope_city = city_norm or state.last_city_norm
            candidates = self.hotels_in_city(scope_city) if scope_city else self.hotels
            if not candidates:
                return "Kriterlere uyan otel bulamadım."
            best_h = self.top_hotels(candidates, n=1)[0]
            state.last_hotel_id = self.hotels.index(best_h)
            if scope_city:
                return f"Değerlendirmelere göre **{scope_city.title()}** için en iyi seçenek: **{self.fmt_hotel_row(best_h)}**"
            return f"Değerlendirmelere göre en iyi seçenek: **{self.fmt_hotel_row(best_h)}**"

        # RECOMMEND
        if INTENT_PATTERNS["RECOMMEND"].search(qn) or INTENT_PATTERNS["ANOTHER"].search(qn):
            scope_city = city_norm or state.last_city_norm
            candidates = self.hotels_in_city(scope_city) if scope_city else self.hotels
            if not candidates:
                return "Kriterlere uyan otel bulamadım."

            topn = self.top_hotels(candidates, n=7)
            if INTENT_PATTERNS["ANOTHER"].search(qn) and state.last_reco_ids:
                used = set(state.last_reco_ids)
                topn2 = [h for h in self.top_hotels(candidates, n=20) if self.hotels.index(h) not in used]
                if topn2:
                    topn = topn2[:7]

            state.last_reco_ids = [self.hotels.index(h) for h in topn]
            state.last_hotel_id = self.hotels.index(topn[0])

            # Use LLM for recommendations if available
            if self.use_llm and self.llm:
                hotel_ids = [self.hotels.index(h) for h in topn[:5]]
                context = self.build_context(hotel_ids)
                return self.llm.generate_answer(context, question)

            header = f"{scope_city.title()} için öneriler (Top 5):" if scope_city else "Öneriler (Top 5):"
            lines = [header]
            for i, h in enumerate(topn[:5], 1):
                lines.append(f"{i}. {self.fmt_hotel_row(h)}")
            return "\n".join(lines)

        # CONTACT
        if INTENT_PATTERNS["CONTACT"].search(qn):
            if hotel_idx is None:
                return "Hangi otelin iletişim bilgisini istediğini anlayamadım. Otel adını yazar mısın?"
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            
            # Use LLM if available
            if self.use_llm and self.llm:
                context = self.build_context([hotel_idx])
                return self.llm.generate_answer(context, question)
            
            lines = [f"**{hotel_name(h)}** iletişim bilgileri:"]
            lines.append(f"Tel: {hotel_phone(h) if hotel_phone(h) else 'Bu bilgi veride mevcut değil.'}")
            lines.append(f"Web sitesi/URL: {hotel_url(h) if hotel_url(h) else 'Bu bilgi veride mevcut değil.'}")
            lines.append("E-posta: Bu bilgi veride mevcut değil.")
            return "\n".join(lines)

        # AMENITY LIST
        if INTENT_PATTERNS["AMENITY_LIST"].search(qn) and hotel_idx is not None:
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            am = hotel_amenities_list(h)
            if not am:
                return f"**{hotel_name(h)}** için olanak bilgisi veride mevcut değil."
            am_short = am[:40]
            return "**{0}** olanaklardan bazıları:\n- {1}".format(hotel_name(h), "\n- ".join(am_short))

        # AMENITY CHECK
        if amenity_key and (INTENT_PATTERNS["AMENITY_CHECK"].search(qn) or "var mi" in qn):
            if hotel_idx is None:
                return "Hangi otel için sorduğunu anlayamadım. Otel adını yazar mısın?"
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            amset = hotel_amenities_set(h)
            targets = [normalize_text(x) for x in AMENITY_MAP.get(amenity_key, [amenity_key])]
            found = any(t in amset for t in targets)
            return (f"Evet. **{hotel_name(h)}** otelinde **{amenity_key}** var."
                    if found else f"Hayır. **{hotel_name(h)}** otelinde **{amenity_key}** bilgisi bulunmuyor.")

        # REVIEWS
        if INTENT_PATTERNS["REVIEWS"].search(qn):
            if hotel_idx is None:
                return "Hangi otelin yorumlarını istediğini anlayamadım. Otel adını yazabilir misin?"
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            
            # Use LLM for review summary if available
            if self.use_llm and self.llm:
                context = self.build_context([hotel_idx])
                return self.llm.generate_answer(context, question)
            
            samples = self.reviews_sample(h, k=3)
            if not samples:
                return f"**{hotel_name(h)}** için yorum verisi veride mevcut değil."
            return f"**{hotel_name(h)}** için örnek yorumlar:\n" + "\n".join(samples)

        # ROOMS
        if INTENT_PATTERNS["ROOMS"].search(qn):
            if hotel_idx is None:
                return "Hangi otelin odalarını sorduğunu anlayamadım. Otel adını yazar mısın?"
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            sr = self.subrating_summary(h)
            if sr:
                prio = [x for x in sr if any(k in normalize_text(x) for k in ["room", "sleep", "service", "clean", "location", "value"])]
                use = prio[:6] if prio else sr[:6]
                return f"**{hotel_name(h)}** alt puanlar (odalar/uyku vb.):\n- " + "\n- ".join(use)
            return f"**{hotel_name(h)}** için oda/alt puan bilgisi veride mevcut değil."

        # LANG
        if INTENT_PATTERNS["LANG"].search(qn):
            if hotel_idx is None:
                return "Hangi otel için sorduğunu anlayamadım. Otel adını yazar mısın?"
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            langs = self.extract_languages(h)
            if langs:
                return f"Veriye göre **{hotel_name(h)}** otelinde konuşulan diller arasında şunlar geçiyor: " + ", ".join(langs)
            return f"**{hotel_name(h)}** için yabancı dil bilgisi veride mevcut değil."

        # LOCATION
        if INTENT_PATTERNS["LOCATION"].search(qn):
            if hotel_idx is None:
                return "Hangi otelin adresini/konumunu sorduğunu anlayamadım. Otel adını yazar mısın?"
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            addr = hotel_address_string(h)
            return "\n".join([
                f"Adres: {addr}" if addr else "Adres: Bu bilgi veride mevcut değil.",
                f"Şehir: {hotel_city(h)}" if hotel_city(h) else "Şehir: -",
                f"Ülke: {hotel_country(h)}" if hotel_country(h) else "Ülke: -",
            ])

        # RATING
        if INTENT_PATTERNS["RATING"].search(qn):
            if hotel_idx is None:
                return "Hangi otelin puanını sorduğunu anlayamadım. Otel adını yazar mısın?"
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            r = hotel_rating(h)
            rc = hotel_review_count(h)
            if r is None:
                return f"**{hotel_name(h)}** için puan bilgisi veride mevcut değil."
            return f"**{hotel_name(h)}** puanı: **{r:.1f}/5.0** ({rc} değerlendirme)" if rc is not None else f"**{hotel_name(h)}** puanı: **{r:.1f}/5.0**"

        # COUNT / LIST city
        if INTENT_PATTERNS["COUNT_CITY"].search(qn):
            c = city_norm or state.last_city_norm
            if not c:
                return "Hangi şehir için saymamı istiyorsun? (Örn: Belek'te kaç otel var?)"
            return f"Veri setinde **{c.title()}** şehrinde **{len(self.hotels_in_city(c))}** otel bulunmaktadır."

        if INTENT_PATTERNS["LIST_CITY"].search(qn):
            c = city_norm or state.last_city_norm
            if not c:
                return "Hangi şehir için listelememi istiyorsun? (Örn: Alanya'da hangi oteller var?)"
            hs = self.hotels_in_city(c)
            if not hs:
                return f"Veri setinde **{c.title()}** için otel bulunamadı."
            topn = self.top_hotels(hs, n=10)
            
            # Use LLM for listing if available
            if self.use_llm and self.llm:
                hotel_ids = [self.hotels.index(h) for h in topn]
                context = self.build_context(hotel_ids)
                return self.llm.generate_answer(context, question)
            
            lines = [f"Veri setinde '{c}' için bazı oteller (top 10):"]
            for i, h in enumerate(topn, 1):
                lines.append(f"{i}. {self.fmt_hotel_row(h)}")
            state.last_hotel_id = self.hotels.index(topn[0])
            return "\n".join(lines)

        # Default: hotel info with RAG
        if hotel_idx is not None:
            h = self.hotels[hotel_idx]
            state.last_hotel_id = hotel_idx
            
            # Use LLM for general hotel info if available
            if self.use_llm and self.llm:
                context = self.build_context([hotel_idx])
                return self.llm.generate_answer(context, question)
            
            r = hotel_rating(h)
            rc = hotel_review_count(h)
            addr = hotel_address_string(h)
            rank = hotel_ranking_string(h)
            am = hotel_amenities_list(h)[:12]

            lines = [f"**{hotel_name(h)}** hakkında kısa bilgi:"]
            if r is not None:
                lines.append(f"Puan: {r:.1f}/5.0" + (f" ({rc} değerlendirme)" if rc is not None else ""))
            if rank:
                lines.append(f"Sıralama: {rank}")
            if addr:
                lines.append(f"Adres: {addr}")
            if hotel_phone(h):
                lines.append(f"Tel: {hotel_phone(h)}")
            if hotel_url(h):
                lines.append(f"URL: {hotel_url(h)}")
            if am:
                lines.append("Öne çıkan olanaklar: " + ", ".join(am))
            return "\n".join(lines)

        return "Bu mod sadece veri setindeki **oteller** hakkında cevap verebilir. Otel adı/şehir/olanak gibi bir bilgiyle tekrar sorar mısın?"


# ----------------------------
# IO helpers
# ----------------------------

def _load_json_from_file(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            if "hotels" in data and isinstance(data["hotels"], list):
                return [x for x in data["hotels"] if isinstance(x, dict)]
            return [data]
    except Exception:
        pass

    hotels: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                hotels.append(obj)
        except Exception:
            continue
    return hotels


def load_hotels(path_or_dir: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path_or_dir):
        raise FileNotFoundError(f"Dataset bulunamadı: {path_or_dir}")

    if os.path.isdir(path_or_dir):
        hotels: List[Dict[str, Any]] = []
        for fn in sorted(os.listdir(path_or_dir)):
            if fn.lower().endswith(".json"):
                try:
                    hotels.extend(_load_json_from_file(os.path.join(path_or_dir, fn)))
                except Exception:
                    continue

        seen = set()
        uniq: List[Dict[str, Any]] = []
        for h in hotels:
            lid = str(h.get("location_id") or "")
            key = lid if lid else hotel_name(h)
            kn = normalize_text(key)
            if kn and kn in seen:
                continue
            if kn:
                seen.add(kn)
            uniq.append(h)

        if not uniq:
            raise ValueError("Klasörden JSON okunamadı (boş veya format uyumsuz).")
        return uniq

    hotels = _load_json_from_file(path_or_dir)
    if not hotels:
        raise ValueError("Dataset formatı okunamadı. JSON/dict/list/JSONL bekleniyor.")
    return hotels


# ----------------------------
# Demo tests + interactive
# ----------------------------

AUTO_TESTS = [
    "Voyage Belek Golf & Spa hakkında bilgi ver",
    "Voyage Belek Golf & Spa puanı kaç?",
    "Voyage Belek Golf & Spa adresi",
    "Voyage Belek Golf & Spa web sitesi",
    "Voyage Belek Golf & Spa otelde havuz var mı",
    "Belek'te en yüksek puanlı oteller hangileri?",
    "Belekteki oteller hangileri?",
    "Belek'te hangi oteller var?",
    "Belek'te kaç otel var?",
    "değerlendirmelere göre baktığında hangisi en iyisi",
    "manavgat içinde güzel bir otel",
    "bana manavgatta bir otel öner",
    "başka bir otel öner",
    "voyage belek mi daha iyi yoksa maxx royal mı",
    "maxx royale yorumlar nasıl birkaç tane göster",
    "maxx royalde yabancı dil konuşuluyor mu",
    "odalar nasıl",
    # NEW: Locative case tests
    "Oli Hotel and Suites hakkında bilgi ver",
    "oli otelinde havuz var mı",
    "oli otelin puanı kaç",
    "maxx royal belek otelinde spa var mı",
    "voyage belek otelin adresi nedir",
]


def print_block(title: str):
    print("\n" + "─" * 88)
    print(title)
    print("─" * 88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=HOTELS_JSON_DIR)
    ap.add_argument("--no-interactive", action="store_true")
    ap.add_argument("--use-llm", action="store_true", help="Use fine-tuned model for RAG")
    ap.add_argument("--peft-path", default=PEFT_MODEL_PATH)
    ap.add_argument("--base-model", default=BASE_MODEL)
    args = ap.parse_args()

    hotels = load_hotels(args.data)
    
    # Initialize LLM if requested
    llm = None
    if args.use_llm:
        try:
            llm = LLMModel(args.base_model, args.peft_path)
        except Exception as e:
            print(f"⚠️ LLM yüklenemedi: {e}")
            print("📊 Sadece kural tabanlı sistem kullanılacak.")
    
    qa = HotelQA(hotels=hotels, llm=llm, use_llm=(llm is not None))
    state = SessionState()

    print("=" * 80)
    print("🎯 OTOMATİK TESTLER (FIXED+ with RAG)")
    print(f"DATA: {args.data}")
    print(f"USE_LLM: {args.use_llm}")
    if args.use_llm:
        print(f"PEFT_MODEL_PATH: {args.peft_path}")
        print(f"BASE_MODEL: {args.base_model}")
    print("=" * 80)

    for i, q in enumerate(AUTO_TESTS, 1):
        print_block(f"SORU {i}: {q}")
        print("💬 CEVAP:")
        print(qa.answer(q, state))

    if args.no_interactive:
        return

    print("\n" + "=" * 80)
    print("💬 İNTERAKTİF MOD (çık / quit ile çık)")
    print("=" * 80)

    while True:
        user_q = input("\n🔍 Sorunuz: ").strip()
        if not user_q:
            continue
        if user_q.lower() in {"quit", "çık", "cik", "exit"}:
            break
        print("\n💬 CEVAP:")
        print(qa.answer(user_q, state))


if __name__ == "__main__":
    main()