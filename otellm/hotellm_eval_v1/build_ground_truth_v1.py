# build_ground_truth_v1.py
# -*- coding: utf-8 -*-
"""
Prepared KB (hotel_kb_v2.jsonl) -> ground_truth.jsonl

Amaç:
- Katman 1: Soru + referans cevap metni
- Katman 2: Soru -> ilgili doc_id listesi (retrieval ground truth)
- Katman 3: Human eval (ayrı CSV şablonu)

Çıktı formatı: JSONL
Her satır örneği:
{
  "qid": "H000123_rating",
  "query_type": "single_fact",
  "query": "Voyage Belek Golf & Spa puanı kaç?",
  "expected_answer": "...",
  "expected_struct": {"hotel": "...", "rating": 4.8, "review_count": 15956},
  "relevant_doc_ids": ["575898"],
  "meta": {"region": "belek"}
}
"""

from __future__ import annotations
import argparse, json, os, re, unicodedata, random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------- Normalization (v9 uyumlu) ----------------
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

# ---------------- Region helper (mini) ----------------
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
REGION_ALIASES = {"çıralı":"cirali","cirali":"cirali","olimpos":"olympos","olympos":"olympos","kaş":"kas","kas":"kas","konyaaltı":"konyaalti","konyaalti":"konyaalti","muratpaşa":"muratpasa","muratpasa":"muratpasa"}
REGION_CANONICAL_MAP = {"kemeragzi":"kundu","guzeloba":"lara","aksu":"kundu"}

def canonical_region_norm(x: str) -> str:
    xn = normalize_text(x)
    xn = REGION_ALIASES.get(xn, xn)
    xn = REGION_CANONICAL_MAP.get(xn, xn)
    return xn

def region_candidates_from_text(text: str) -> List[str]:
    tn = normalize_text(text or "")
    found = []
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

# ---------------- Prepared KB parsing (robust) ----------------
RE_LINE = {
    "name": re.compile(r"(?im)^\s*(?:otel\s*ad[ıi]|hotel\s*name|name)\s*:\s*(.+?)\s*$"),
    "rating": re.compile(r"(?im)^\s*(?:puan|rating)\s*:\s*([0-9]+(?:\.[0-9]+)?)"),
    "amenities": re.compile(r"(?im)^\s*(?:olanaklar|amenities|features)\s*:\s*(.+?)\s*$"),
}
def _split_csvish(s: str) -> List[str]:
    if not s: return []
    parts = re.split(r"[,;|]\s*|\n+", s.strip())
    return [p.strip() for p in parts if p.strip()]

def _extract_text_payload(obj: Dict[str, Any]) -> str:
    for k in ("context","text","content","document","doc","chunk","passage"):
        if isinstance(obj.get(k), str) and obj.get(k).strip():
            return obj[k].strip()
    for k in ("meta","metadata","info"):
        if isinstance(obj.get(k), dict):
            d = obj[k]
            for kk in ("context","text","content"):
                if isinstance(d.get(kk), str) and d.get(kk).strip():
                    return d[kk].strip()
    return ""

@dataclass
class HotelDoc:
    doc_id: str
    name: str
    rating: Optional[float]
    review_count: Optional[int]
    amenities: List[str] = field(default_factory=list)
    raw_text: str = ""
    region: str = ""

def parse_doc(obj: Dict[str, Any], fallback_id: int) -> HotelDoc:
    meta: Dict[str, Any] = {}
    for k in ("meta","metadata","info"):
        if isinstance(obj.get(k), dict):
            meta.update(obj[k])

    text = _extract_text_payload(obj) or _extract_text_payload(meta)

    name = (obj.get("name") or obj.get("hotel_name") or meta.get("name") or meta.get("hotel_name") or "").strip()
    if not name and text:
        m = RE_LINE["name"].search(text)
        if m: name = m.group(1).strip()

    rating = _safe_float(obj.get("rating") if obj.get("rating") is not None else meta.get("rating"))
    review_count = _safe_int(obj.get("review_count") if obj.get("review_count") is not None else meta.get("review_count"))

    amenities = obj.get("amenities") if isinstance(obj.get("amenities"), list) else (meta.get("amenities") if isinstance(meta.get("amenities"), list) else [])
    if not amenities and text:
        m = RE_LINE["amenities"].search(text)
        if m: amenities = _split_csvish(m.group(1))

    doc_id = str(obj.get("location_id") or obj.get("id") or meta.get("location_id") or meta.get("id") or obj.get("doc_id") or fallback_id)

    # region detection (best effort)
    region_text = " ".join([name or "", text or "", str(meta.get("address_string") or ""), str(obj.get("ranking_string") or "")])
    regs = region_candidates_from_text(region_text)
    region = regs[0] if regs else "antalya"
    region = canonical_region_norm(region)

    return HotelDoc(
        doc_id=doc_id,
        name=name,
        rating=rating,
        review_count=review_count,
        amenities=[a.strip() for a in amenities if isinstance(a, str) and a.strip()],
        raw_text=text or "",
        region=region,
    )

def load_kb_jsonl(path: str) -> List[HotelDoc]:
    docs: List[HotelDoc] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                docs.append(parse_doc(obj, i))
    return docs

# ---------------- Templates ----------------
FACT_TEMPLATES = [
    "{name} puanı kaç?",
    "{name} kaç puan almış?",
    "{name} otelinin puanı nedir?",
]
REVCOUNT_TEMPLATES = [
    "{name} kaç değerlendirmeye sahip?",
    "{name} yorum sayısı kaç?",
]
AMENITY_TEMPLATES = [
    "{name} otelinde havuz var mı?",
    "{name} denize sıfır mı?",
    "{name} otelinde spa var mı?",
    "{name} otelinde Wi-Fi var mı?",
]

# Basit expected answer şablonları (evaluate script ile uyumlu)
def expected_fact_answer(name: str, rating: Optional[float], review_count: Optional[int]) -> str:
    if rating is None:
        return f"{name} için bu bilgi veride mevcut değil."
    if review_count is not None:
        return f"{name} — Puan: {rating:.1f}/5.0 ({review_count} değerlendirme)"
    return f"{name} — Puan: {rating:.1f}/5.0"

def expected_revcount_answer(name: str, review_count: Optional[int]) -> str:
    if review_count is None:
        return f"{name} için bu bilgi veride mevcut değil."
    return f"{name} — Yorum/Değerlendirme: {review_count}"

# Amenity expected: sadece KB’de açık sinyal varsa "evet", değilse "bilgi yok"
def amenity_key_from_question(q: str) -> str:
    qn = normalize_text(q)
    if "havuz" in qn: return "pool"
    if "spa" in qn or "hamam" in qn or "sauna" in qn: return "spa"
    if "wifi" in qn or "wi fi" in qn or "internet" in qn: return "wifi"
    if "denize" in qn and ("sifir" in qn or "sıfır" in q): return "beachfront"
    return ""

def amenity_present(h: HotelDoc, key: str) -> bool:
    aset = {normalize_text(a) for a in h.amenities}
    rt = normalize_text(h.raw_text)
    if key == "pool":
        targets = ["pool","indoor pool","outdoor pool","kids pool","water park","aqua park","waterslide","havuz"]
    elif key == "spa":
        targets = ["spa","sauna","steam room","hammam","turkish bath","hamam","sauna"]
    elif key == "wifi":
        targets = ["wifi","free wifi","internet","free internet","public wifi"]
    elif key == "beachfront":
        targets = ["beachfront","denize sifir","denize sıfır"]
    else:
        targets = []
    tnorm = [normalize_text(x) for x in targets]
    return any(t in aset for t in tnorm) or any(t in rt for t in tnorm)

def expected_amenity_answer(name: str, present: Optional[bool]) -> str:
    if present is True:
        return f"Evet ✅ {name} için veride mevcut."
    return "Bu bilgi veride mevcut değil."

# ---------------- Ground truth generation ----------------
def make_examples_for_hotel(h: HotelDoc, per_hotel: int, rng: random.Random) -> List[Dict[str, Any]]:
    ex = []

    # 1) rating question
    q = rng.choice(FACT_TEMPLATES).format(name=h.name)
    ex.append({
        "qid": f"H{h.doc_id}_rating",
        "query_type": "single_fact",
        "query": q,
        "expected_answer": expected_fact_answer(h.name, h.rating, h.review_count),
        "expected_struct": {"hotel": h.name, "doc_id": h.doc_id, "rating": h.rating, "review_count": h.review_count},
        "relevant_doc_ids": [h.doc_id],
        "meta": {"region": h.region},
    })

    # 2) review_count question
    q2 = rng.choice(REVCOUNT_TEMPLATES).format(name=h.name)
    ex.append({
        "qid": f"H{h.doc_id}_reviews",
        "query_type": "single_fact",
        "query": q2,
        "expected_answer": expected_revcount_answer(h.name, h.review_count),
        "expected_struct": {"hotel": h.name, "doc_id": h.doc_id, "review_count": h.review_count},
        "relevant_doc_ids": [h.doc_id],
        "meta": {"region": h.region},
    })

    # 3) amenity yes/no question (random pick)
    q3 = rng.choice(AMENITY_TEMPLATES).format(name=h.name)
    key = amenity_key_from_question(q3)
    present = amenity_present(h, key) if key else None
    ex.append({
        "qid": f"H{h.doc_id}_amen_{key or 'x'}",
        "query_type": "amenity_yesno",
        "query": q3,
        "expected_answer": expected_amenity_answer(h.name, True if present else None),
        "expected_struct": {"hotel": h.name, "doc_id": h.doc_id, "amenity_key": key, "amenity_present": bool(present)},
        "relevant_doc_ids": [h.doc_id],
        "meta": {"region": h.region},
    })

    rng.shuffle(ex)
    return ex[:max(1, per_hotel)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", required=True, help="prepared KB jsonl path (hotel_kb_v2.jsonl)")
    ap.add_argument("--out", required=True, help="output ground_truth.jsonl path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-hotels", type=int, default=99999)
    ap.add_argument("--per-hotel", type=int, default=3, help="kaç soru/hotel (1-3 önerilir)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    docs = load_kb_jsonl(args.kb)
    docs = [d for d in docs if d.name][:args.max_hotels]

    out_rows: List[Dict[str, Any]] = []
    for h in docs:
        out_rows.extend(make_examples_for_hotel(h, per_hotel=args.per_hotel, rng=rng))

    # Bölge bazlı birkaç liste sorusu (filtreli)
    regions = {}
    for h in docs:
        regions.setdefault(h.region, []).append(h)
    region_keys = sorted(regions.keys())
    sample_regions = region_keys[:]
    rng.shuffle(sample_regions)
    sample_regions = sample_regions[:min(8, len(sample_regions))]

    # List queries: "Kemer'de en az 1000 yorum + havuz" gibi (expected_answer list format değil; struct list)
    for r in sample_regions:
        q = f"{r} bölgesinde havuzlu otel öner en az 500 yorum olsun"
        # relevant_doc_ids: tüm region (katman2 için); değerlendirme katman1'de beklenen üst liste compute işini evaluate tarafı yapabilir
        out_rows.append({
            "qid": f"R{r}_list_pool_500",
            "query_type": "list_filter",
            "query": q,
            "expected_answer": "",  # list output değişebilir, struct üzerinden kontrol edilecek
            "expected_struct": {"region": r, "filters": {"min_reviews": 500, "amenity": "pool"}},
            "relevant_doc_ids": [h.doc_id for h in regions[r]],
            "meta": {"region": r},
        })

    with open(args.out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[OK] hotels={len(docs)} examples={len(out_rows)} -> {args.out}")

if __name__ == "__main__":
    main()
