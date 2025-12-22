"""
Otel LLM RAG + Fine-tuning Sistemi (Tek Dosya)
- 239 TripAdvisor otel JSON'ları
- Llama 3.1 8B Instruct
- QLoRA 4-bit fine-tuning
- Otomatik tag çıkarımı (kids-friendly/pet/breakfast/entertainment vb.)
- Otel dışı sorulara cevap vermez -> nazikçe otel sorusuna yönlendirir
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:128")

import re
import json
import glob
from typing import List, Dict, Any, Optional, Tuple

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# ============================================================
# KONFİGÜRASYON
# ============================================================

HOTELS_PATH = r"/mnt/c/Users/user/dev/hoteLLM/tripadvisor_hotels/detailed_hotels"
OUTPUT_DIR = r"/mnt/c/Users/user/dev/hoteLLM/hotel_llm_model_llama"
TRAINING_DATA_FILE = r"/mnt/c/Users/user/dev/hoteLLM/hotel_training_data.json"

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
# Alternatif: "google/gemma-2-9b-it"

# ------------------------------------------------------------
# Tag kuralları (amenities + description)
# ------------------------------------------------------------

# Not: Amenity listende "English, German..." gibi diller de gelebiliyor.
LANG_TOKENS = {"english", "german", "french", "russian", "turkish", "arabic", "spanish", "italian"}

TAG_RULES = {
    # Aile / çocuk
    "kids_friendly": [
        "family rooms", "kids activities", "kids club", "babysitting",
        "children's playground", "indoor play area", "kid-friendly buffet",
        "kids' meals", "strollers", "water park", "highchairs"
    ],
    "kids_pool": ["kids pool", "children's pool", "childrens pool", "children pool"],
    "playground": ["children's playground", "indoor play area", "kids' outdoor play", "playground", "game room"],

    # Evcil hayvan
    "pet_friendly": ["pet friendly", "pets allowed", "dogs allowed", "cats allowed"],

    # Kahvaltı
    "breakfast": ["breakfast included", "breakfast available", "breakfast buffet"],

    # Eğlence / animasyon
    "entertainment": [
        "entertainment staff", "evening entertainment",
        "nightclub", "dj", "live music", "shows", "animation"
    ],

    # Genel popüler
    "pool": ["pool", "indoor pool", "outdoor pool", "heated pool", "adult pool"],
    "spa": ["spa", "sauna", "steam room", "hammam", "massage", "facial treatments"],
    "fitness": ["fitness center", "gym", "fitness"],
    "beachfront": ["beachfront", "private beaches", "beach access"],
    "wifi": ["wifi", "free wifi", "internet", "free internet"],
    "parking": ["free parking", "parking", "valet parking"],
    "restaurant": ["restaurant", "bar/lounge", "snack bar", "coffee shop"],
    "golf": ["golf course", "golf"],
    "waterpark": ["water park", "waterslide"],
}

DESC_KEYWORDS = {
    # Açıklamada geçen kavramlar (temkinli)
    "world_cuisine": ["international cuisine", "world cuisine", "international", "cuisine 24", "a la carte", "à la carte"],
    "all_inclusive": ["all inclusive", "ultra all inclusive", "ultra her şey dahil", "her şey dahil"],
}


# ============================================================
# GPU KONTROL
# ============================================================

def check_gpu() -> float:
    if not torch.cuda.is_available():
        raise RuntimeError("❌ GPU bulunamadı! CUDA gerekli.")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {vram_gb:.1f} GB")
    print(f"   CUDA: {torch.version.cuda}\n")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return vram_gb


VRAM_GB = check_gpu()
DEVICE = "cuda"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def auto_settings() -> Tuple[int, int, int]:
    # max_len, batch_size, grad_accum
    if VRAM_GB < 10:
        return 256, 1, 16
    if VRAM_GB < 16:
        return 384, 1, 8
    if VRAM_GB < 24:
        return 512, 2, 4
    return 512, 4, 2


MAX_LENGTH, BATCH_SIZE, GRAD_ACCUM = auto_settings()

print("⚙️  Auto Settings:")
print(f"   Max Length: {MAX_LENGTH}")
print(f"   Batch Size: {BATCH_SIZE}")
print(f"   Grad Accum: {GRAD_ACCUM}")
print(f"   Dtype: {DTYPE}\n")


# ============================================================
# TAG / METİN YARDIMCILARI
# ============================================================

def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def hotel_amenities_lower(hotel: Dict[str, Any]) -> List[str]:
    am = hotel.get("amenities", []) or []
    return [norm(str(x)) for x in am if str(x).strip()]


def extract_languages_from_amenities(am_lower: List[str]) -> List[str]:
    langs = []
    for a in am_lower:
        if a in LANG_TOKENS and a not in langs:
            langs.append(a)
    return langs


def has_any(am_lower: List[str], keywords: List[str]) -> bool:
    keys = [norm(k) for k in keywords]
    for a in am_lower:
        for k in keys:
            if k and k in a:
                return True
    return False


def has_any_in_text(text: str, keywords: List[str]) -> bool:
    t = norm(text)
    for k in keywords:
        if norm(k) in t:
            return True
    return False


def extract_tags(hotel: Dict[str, Any]) -> Dict[str, Any]:
    am_lower = hotel_amenities_lower(hotel)
    desc = hotel.get("description", "") or ""

    tags_bool: Dict[str, bool] = {}
    for tag, keywords in TAG_RULES.items():
        tags_bool[tag] = has_any(am_lower, keywords)

    # açıklama temelli tag'ler (temkinli)
    desc_tags_bool: Dict[str, bool] = {}
    for tag, keywords in DESC_KEYWORDS.items():
        desc_tags_bool[tag] = has_any_in_text(desc, keywords)

    langs = extract_languages_from_amenities(am_lower)

    # final tag list (sadece True olanlar)
    tag_list = [t for t, v in {**tags_bool, **desc_tags_bool}.items() if v]

    return {
        "tags": tag_list,
        "tags_bool": {**tags_bool, **desc_tags_bool},
        "languages": langs,
    }


# ============================================================
# VERİ İŞLEME
# ============================================================

class HotelDataProcessor:
    def __init__(self, hotels_dir: str):
        self.hotels_dir = hotels_dir
        self.hotels: List[Dict[str, Any]] = []
        self._load_all_hotels()

    def _load_all_hotels(self):
        print(f"📂 Otel verileri yükleniyor: {self.hotels_dir}")
        json_files = glob.glob(os.path.join(self.hotels_dir, "*.json"))
        if not json_files:
            raise FileNotFoundError(f"❌ JSON dosyası bulunamadı: {self.hotels_dir}")
        print(f"   Bulunan dosya sayısı: {len(json_files)}")

        for i, path in enumerate(json_files, 1):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.hotels.append(data)
                if i % 50 == 0:
                    print(f"   Yüklendi: {i}/{len(json_files)}")
            except Exception as e:
                print(f"   ⚠️  Hata ({os.path.basename(path)}): {e}")

        print(f"✅ Toplam {len(self.hotels)} otel yüklendi\n")

    @staticmethod
    def _get(d: Dict[str, Any], *keys, default=""):
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict):
                return default
            cur = cur.get(k)
            if cur is None:
                return default
        return cur if cur else default

    def _create_context(self, hotel: Dict[str, Any]) -> str:
        parts: List[str] = []

        name = self._get(hotel, "name", default="Bilinmeyen Otel")
        parts.append(f"Otel Adı: {name}")

        url = hotel.get("url") or ""
        phone = hotel.get("phone") or ""
        if url:
            parts.append(f"URL: {url}")
        if phone:
            parts.append(f"Tel: {phone}")

        city = self._get(hotel, "address", "city")
        country = self._get(hotel, "address", "country")
        address = self._get(hotel, "address", "address_string")

        if city or country:
            parts.append(f"Şehir: {city}, {country}".strip(", "))
        if address:
            parts.append(f"Adres: {address}")

        rating = hotel.get("rating")
        review_count = hotel.get("review_count", 0)
        if rating:
            parts.append(f"Puan: {rating}/5.0 ({review_count} değerlendirme)")

        ranking = self._get(hotel, "ranking", "ranking_string")
        if ranking:
            parts.append(f"Sıralama: {ranking}")

        # TAGS
        tg = extract_tags(hotel)
        tags = tg.get("tags", [])
        langs = tg.get("languages", [])
        if tags:
            parts.append("Etiketler: " + ", ".join(tags[:12]))
        if langs:
            parts.append("Konuşulan diller (veride geçen): " + ", ".join(langs[:8]))

        amenities = hotel.get("amenities", []) or []
        if amenities:
            parts.append("Olanaklar: " + ", ".join(amenities[:18]))

        desc = hotel.get("description", "") or ""
        if desc:
            desc_clean = desc.replace("\n", " ").strip()
            if len(desc_clean) > 420:
                desc_clean = desc_clean[:420] + "..."
            parts.append(f"Açıklama: {desc_clean}")

        subratings = hotel.get("subratings", {}) or {}
        if subratings:
            sr_list = []
            for sr in subratings.values():
                n = sr.get("localized_name")
                v = sr.get("value")
                if n and v:
                    sr_list.append(f"{n}: {v}/5.0")
            if sr_list:
                parts.append("Alt Puanlar: " + ", ".join(sr_list[:6]))

        reviews = hotel.get("reviews", []) or []
        if reviews:
            parts.append("Müşteri Yorumları:")
            for i, rev in enumerate(reviews[:2], 1):
                title = (rev.get("title") or "").strip()
                text = (rev.get("text") or "").strip()
                r = rev.get("rating", 0)
                if text:
                    t = text.replace("\n", " ").strip()
                    if len(t) > 160:
                        t = t[:160] + "..."
                    parts.append(f"{i}. ({r}/5) {title}: {t}".strip())

        return "\n".join(parts)

    def create_training_examples(self) -> List[Dict[str, str]]:
        examples: List[Dict[str, str]] = []
        print("🔨 Eğitim örnekleri oluşturuluyor...")

        # --- Otel dışı sorular için yönlendirme (negatif örnekler) ---
        non_hotel_redirect = (
            "Ben yalnızca otellerle ilgili soruları yanıtlayabiliyorum. "
            "İstersen otel adı veya şehir söyle (ör. 'Belek’te havuzlu otel öner' ya da 'Maxx Royal Belek puanı kaç?'), "
            "hemen yardımcı olayım."
        )
        examples.extend([
            {"instruction": "2 kere 3 kaç yapar", "context": "", "output": non_hotel_redirect},
            {"instruction": "senin adın ne", "context": "", "output": non_hotel_redirect},
            {"instruction": "bugün hava nasıl", "context": "", "output": non_hotel_redirect},
            {"instruction": "bana motivasyon ver", "context": "", "output": non_hotel_redirect},
            {"instruction": "merhaba nasılsın", "context": "", "output": non_hotel_redirect},
            {"instruction": "hangi modeli kullanıyorsun", "context": "", "output": non_hotel_redirect},
        ])

        for idx, hotel in enumerate(self.hotels, 1):
            name = self._get(hotel, "name", default="Bilinmeyen Otel")
            ctx = self._create_context(hotel)

            city = self._get(hotel, "address", "city")
            country = self._get(hotel, "address", "country")
            address = self._get(hotel, "address", "address_string")
            rating = hotel.get("rating")
            review_count = hotel.get("review_count", 0)
            amenities = hotel.get("amenities", []) or []
            reviews = hotel.get("reviews", []) or []
            subratings = hotel.get("subratings", {}) or {}
            ranking = self._get(hotel, "ranking", "ranking_string")
            desc = hotel.get("description", "") or ""
            url = hotel.get("url") or ""
            phone = hotel.get("phone") or ""

            tg = extract_tags(hotel)
            tags = tg.get("tags", [])
            tb = tg.get("tags_bool", {})
            langs = tg.get("languages", [])

            # -----------------------------
            # 1) Genel bilgi
            # -----------------------------
            summary = f"{name}, {city} {country}'de bulunan bir oteldir.".strip()
            if rating:
                summary += f" {review_count} değerlendirme ile {rating}/5.0 puan almıştır."
            if ranking:
                summary += f" {ranking}"

            examples.append({
                "instruction": f"{name} hakkında bilgi ver.",
                "context": ctx,
                "output": summary,
            })

            examples.append({
                "instruction": f"{name} oteli nasıl bir yer?",
                "context": ctx,
                "output": summary + (f" Otelde {', '.join(amenities[:6])} gibi olanaklar bulunmaktadır." if amenities else ""),
            })

            # Detay/description
            if desc:
                d = desc.replace("\n", " ").strip()
                if len(d) > 520:
                    d = d[:520] + "..."
                examples.append({
                    "instruction": f"{name} hakkında detaylı bilgi verir misin?",
                    "context": ctx,
                    "output": d,
                })

            # "iyi mi?" (rating'e göre kısa)
            if rating:
                examples.append({
                    "instruction": f"{name} iyi bir otel mi?",
                    "context": ctx,
                    "output": (
                        f"{name}, {rating}/5.0 puan ile {review_count} müşteri tarafından değerlendirilmiş. " +
                        ("Ortalama üstü bir otel." if rating >= 4.0 else "Ortalama bir otel." if rating >= 3.0 else "Ortalama altı bir otel.")
                    ),
                })

            # -----------------------------
            # 2) Konum / iletişim
            # -----------------------------
            if city or country:
                examples.append({
                    "instruction": f"{name} nerede?",
                    "context": ctx,
                    "output": f"{name}, {city}, {country}'de bulunmaktadır.".replace("  ", " ").strip(" ,"),
                })
                if city:
                    examples.append({
                        "instruction": f"{name} hangi şehirde?",
                        "context": ctx,
                        "output": f"{city}'de yer almaktadır.",
                    })
                if address:
                    examples.append({
                        "instruction": f"{name} adres bilgisi nedir?",
                        "context": ctx,
                        "output": f"Adres: {address}",
                    })
                examples.append({
                    "instruction": f"{name} hangi bölgede?",
                    "context": ctx,
                    "output": f"{name}, {city} bölgesinde yer almaktadır." if city else f"{name}, {country} bölgesinde yer almaktadır.",
                })

            # İletişim (url/phone)
            examples.append({
                "instruction": f"{name} web sitesi nedir?",
                "context": ctx,
                "output": f"Web sitesi/URL: {url}" if url else "Bu bilgi mevcut değil.",
            })
            examples.append({
                "instruction": f"{name} telefon numarası nedir?",
                "context": ctx,
                "output": f"Tel: {phone}" if phone else "Bu bilgi mevcut değil.",
            })

            # -----------------------------
            # 3) Puan / sıralama
            # -----------------------------
            if rating:
                examples.append({
                    "instruction": f"{name} puanı kaç?",
                    "context": ctx,
                    "output": f"{rating}/5.0 puan",
                })
                examples.append({
                    "instruction": f"{name} kaç puan almış?",
                    "context": ctx,
                    "output": f"{name}, {review_count} değerlendirme ile {rating}/5.0 puan almıştır.",
                })
                examples.append({
                    "instruction": f"{name} kaç değerlendirme almış?",
                    "context": ctx,
                    "output": f"{review_count} müşteri değerlendirmesi almıştır.",
                })
                if ranking:
                    examples.append({
                        "instruction": f"{name} sıralaması nedir?",
                        "context": ctx,
                        "output": ranking,
                    })

            # -----------------------------
            # 4) Olanaklar
            # -----------------------------
            if amenities:
                examples.append({
                    "instruction": f"{name} olanakları neler?",
                    "context": ctx,
                    "output": f"{name}'de şu olanaklar bulunmaktadır: {', '.join(amenities[:14])}",
                })
                examples.append({
                    "instruction": f"{name}'de hangi imkanlar var?",
                    "context": ctx,
                    "output": f"Otelde {', '.join(amenities[:12])} gibi olanaklar mevcuttur.",
                })

                # Hedefli "var mı?" örnekleri (tag'lerden)
                if tb.get("pool", False):
                    examples.append({"instruction": f"{name}'de havuz var mı?", "context": ctx, "output": "Evet, havuz bulunmaktadır."})
                else:
                    examples.append({"instruction": f"{name}'de havuz var mı?", "context": ctx, "output": "Bu bilgi mevcut değil."})

                if tb.get("wifi", False):
                    examples.append({"instruction": f"{name}'de wifi var mı?", "context": ctx, "output": "Evet, internet bağlantısı mevcuttur."})
                else:
                    examples.append({"instruction": f"{name}'de wifi var mı?", "context": ctx, "output": "Bu bilgi mevcut değil."})

                if tb.get("spa", False):
                    examples.append({"instruction": f"{name}'de spa var mı?", "context": ctx, "output": "Evet, spa/sauna gibi olanaklar olduğuna dair bilgi var."})
                else:
                    examples.append({"instruction": f"{name}'de spa var mı?", "context": ctx, "output": "Bu bilgi mevcut değil."})

                if tb.get("fitness", False):
                    examples.append({"instruction": f"{name}'de fitness var mı?", "context": ctx, "output": "Evet, fitness merkezi bilgisi bulunuyor."})
                else:
                    examples.append({"instruction": f"{name}'de fitness var mı?", "context": ctx, "output": "Bu bilgi mevcut değil."})

            # -----------------------------
            # 5) Yorumlar
            # -----------------------------
            if reviews and rating:
                examples.append({
                    "instruction": f"{name} müşteri yorumları nasıl?",
                    "context": ctx,
                    "output": f"{name} toplam {review_count} müşteri yorumu almış ve {rating}/5.0 puan ile değerlendirilmiştir.",
                })
                examples.append({
                    "instruction": f"{name} hakkında ne düşünülüyor?",
                    "context": ctx,
                    "output": f"{review_count} müşteri yorumu mevcut. Ortalama {rating}/5.0 puan almıştır.",
                })
                # birkaç yorum göster
                samples = []
                for rev in reviews[:2]:
                    rt = rev.get("rating", 0)
                    title = (rev.get("title") or "").strip()
                    text = (rev.get("text") or "").replace("\n", " ").strip()
                    if len(text) > 180:
                        text = text[:180] + "..."
                    if text:
                        samples.append(f"- ({rt}/5) {title}: {text}".strip())
                if samples:
                    examples.append({
                        "instruction": f"{name} yorumlardan birkaç tane göster",
                        "context": ctx,
                        "output": "\n".join(samples),
                    })

            # -----------------------------
            # 6) Subratings (odalar/temizlik/servis...)
            # -----------------------------
            for sr in subratings.values():
                sr_name = sr.get("name", "")
                sr_value = sr.get("value", "")
                if not sr_value:
                    continue
                if sr_name == "rate_value":
                    examples.append({"instruction": f"{name} fiyat performans açısından nasıl?", "context": ctx, "output": f"Fiyat-performans açısından {sr_value}/5.0 puan almıştır."})
                elif sr_name == "rate_cleanliness":
                    examples.append({"instruction": f"{name} temizlik açısından nasıl?", "context": ctx, "output": f"Temizlik açısından {sr_value}/5.0 puan almıştır."})
                    examples.append({"instruction": f"{name} temiz mi?", "context": ctx, "output": f"Temizlik puanı {sr_value}/5.0'dir."})
                elif sr_name == "rate_service":
                    examples.append({"instruction": f"{name} servis kalitesi nasıl?", "context": ctx, "output": f"Servis kalitesi {sr_value}/5.0 puan almıştır."})
                elif sr_name == "rate_location":
                    examples.append({"instruction": f"{name} konum olarak nasıl?", "context": ctx, "output": f"Konum açısından {sr_value}/5.0 puan almıştır."})
                elif sr_name == "rate_room":
                    examples.append({"instruction": f"{name} odaları nasıl?", "context": ctx, "output": f"Oda kalitesi {sr_value}/5.0 puan almıştır."})
                elif sr_name == "rate_sleep":
                    examples.append({"instruction": f"{name} uyku kalitesi nasıl?", "context": ctx, "output": f"Uyku kalitesi {sr_value}/5.0 puan almıştır."})

            # -----------------------------
            # 7) Aile / çocuk / pet / kahvaltı / yemek / eğlence (İSTEDİĞİN KISIM)
            # -----------------------------
            # Ailemle gidebilir miyim?
            examples.append({
                "instruction": f"{name} aile için uygun mu? Ailemle gidebilir miyim?",
                "context": ctx,
                "output": (
                    f"Evet. {name} aile/çocuk odaklı olanaklar içeriyor (ör. Kids Club/Kids Activities/Family Rooms gibi)."
                    if tb.get("kids_friendly", False) else
                    "Bu bilgi mevcut değil."
                ),
            })

            examples.append({
                "instruction": f"{name}'de çocuk oyun alanı var mı?",
                "context": ctx,
                "output": "Evet, çocuklar için oyun/aktivite alanı bilgisi bulunuyor." if tb.get("playground", False) else "Bu bilgi mevcut değil.",
            })

            examples.append({
                "instruction": f"{name}'de çocuk havuzu var mı?",
                "context": ctx,
                "output": "Evet, çocuk havuzu bilgisi bulunuyor." if tb.get("kids_pool", False) else "Bu bilgi mevcut değil.",
            })

            examples.append({
                "instruction": f"{name} hayvan dostu mu? Evcil hayvan kabul ediyor mu?",
                "context": ctx,
                "output": "Evet, evcil hayvan kabul edildiğine dair bilgi var." if tb.get("pet_friendly", False) else "Bu bilgi mevcut değil.",
            })

            examples.append({
                "instruction": f"{name}'de kahvaltı var mı?",
                "context": ctx,
                "output": "Evet, kahvaltı ile ilgili bilgi bulunuyor." if tb.get("breakfast", False) else "Bu bilgi mevcut değil.",
            })

            # Yemek çeşitleri (çoğunlukla veride net yok -> temkinli)
            examples.append({
                "instruction": f"{name}'de yemek çeşitleri neler?",
                "context": ctx,
                "output": (
                    "Bu bilgi mevcut değil."
                    if not (tb.get("restaurant", False) or tb.get("world_cuisine", False)) else
                    "Yemek çeşitleri tek tek listelenmiyor; ancak restoran/à la carte gibi yeme-içme seçeneklerine dair bilgi var."
                ),
            })

            examples.append({
                "instruction": f"{name}'de dünya mutfağı / international cuisine var mı?",
                "context": ctx,
                "output": "Evet, açıklamada dünya/uluslararası mutfak vurgusu geçiyor." if tb.get("world_cuisine", False) else "Bu bilgi mevcut değil.",
            })

            examples.append({
                "instruction": f"{name}'de animasyon, akşam eğlencesi veya etkinlik var mı?",
                "context": ctx,
                "output": "Evet, eğlence/etkinlik olduğuna dair bilgiler bulunuyor." if tb.get("entertainment", False) else "Bu bilgi mevcut değil.",
            })

            # Çoklu şartlı soru örneği (modelin “birden fazla şeyi” aynı anda kontrol etmesi için)
            examples.append({
                "instruction": f"{name}'de çocuk havuzu ve kids club var mı?",
                "context": ctx,
                "output": (
                    "Evet, hem çocuk havuzu hem de kids club/çocuk aktiviteleri bilgisi bulunuyor."
                    if (tb.get("kids_pool", False) and tb.get("kids_friendly", False))
                    else "Bu bilgi mevcut değil."
                ),
            })

            # Diller
            examples.append({
                "instruction": f"{name}'de yabancı dil konuşuluyor mu?",
                "context": ctx,
                "output": (
                    f"Konuşulan diller arasında şunlar geçiyor: {', '.join(langs)}"
                    if langs else "Bu bilgi mevcut değil."
                ),
            })

            # -----------------------------
            # 8) Anti-hallucination (veride yoksa kesin cümle)
            # -----------------------------
            missing_info = [
                ("e-posta", hotel.get("email")),
                ("check-in saati", hotel.get("check_in_time")),
                ("check-out saati", hotel.get("check_out_time")),
                ("fiyat bilgisi", hotel.get("price")),
            ]
            for label, value in missing_info[:2]:
                if not value:
                    examples.append({
                        "instruction": f"{name} {label} nedir?",
                        "context": ctx,
                        "output": "Bu bilgi mevcut değil.",
                    })

            # -----------------------------
            # 9) Şehir önerisi (tek otelli örnek, RAG tarafına yardımcı)
            # -----------------------------
            if city and rating:
                examples.append({
                    "instruction": f"{city}'de hangi otel önerirsin?",
                    "context": ctx,
                    "output": (
                        f"{name}, {city}'de {rating}/5.0 puan ile iyi bir seçenektir."
                        if rating >= 3.5 else
                        f"{name}, {city}'de {rating}/5.0 puan almış bir oteldir."
                    ),
                })

            if city and rating and tb.get("kids_friendly", False):
                examples.append({
                    "instruction": f"{city}'de aile tatili için otel önerir misin?",
                    "context": ctx,
                    "output": f"{name}, {city}'de aile/çocuk odaklı olanaklar içerdiği için iyi bir seçenek olabilir.",
                })

            if idx % 50 == 0:
                print(f"   İşlenen: {idx}/{len(self.hotels)} otel - {len(examples)} örnek")

        print(f"\n✅ Toplam {len(examples)} eğitim örneği oluşturuldu")
        print(f"   Otel başına ortalama: {len(examples) / max(1, len(self.hotels)):.1f} örnek\n")
        return examples

    def save_training_data(self, output_file: str) -> List[Dict[str, str]]:
        examples = self.create_training_examples()
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(examples, f, ensure_ascii=False, indent=2)
        size_mb = os.path.getsize(output_file) / (1024 * 1024)
        print("💾 Eğitim verisi kaydedildi:")
        print(f"   {output_file} ({size_mb:.2f} MB)\n")
        return examples


# ============================================================
# FINE-TUNING
# ============================================================

class HotelLLMTrainer:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

    def load_model(self):
        print(f"🤖 Model yükleniyor: {self.model_name}\n")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=DTYPE,
            bnb_4bit_use_double_quant=True,
        )

        print("   📝 Tokenizer yükleniyor...")
        # Not: Llama-3.1 gibi gated modellerde HF token gerekebilir.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, token=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        print("   🧠 Model (4-bit QLoRA) yükleniyor...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            token=True,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=DTYPE,
            trust_remote_code=True,
        )

        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable()
        self.model = prepare_model_for_kbit_training(self.model)
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()

        print("✅ Model yüklendi\n")

    def setup_lora(self):
        print("🔧 LoRA ayarlanıyor...\n")
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        print()

    def _format_prompt(self, example: Dict[str, str]) -> str:
        context = (example.get("context") or "").strip()
        instruction = (example.get("instruction") or "").strip()
        output = (example.get("output") or "").strip()

        system = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Sen Türkçe konuşan bir asistansın.\n"
            "\n"
            "KURAL 1 — Sadece otel soruları:\n"
            "- Oteller hakkında bilgi, puan, adres, şehir, sıralama, olanaklar, yorumlar, alt puanlar vb. soruları yanıtla.\n"
            "- Yanıtın yalnızca verilen 'Otel Bilgileri' içeriğine dayanmalı.\n"
            "- Veride olmayan bir otel bilgisi sorulursa tam olarak şunu yaz: 'Bu bilgi mevcut değil.'\n"
            "- Yeni otel ismi/telefon/web/e-posta uydurma.\n"
            "\n"
            "KURAL 2 — Otel dışı sorular:\n"
            "- Otellerle ilgili değilse (matematik, genel sohbet, kişisel sorular vb.) cevap verme.\n"
            "- Kısa ve nazik bir yönlendirme yap: Kullanıcıdan otel adı/şehir/olanak iste.\n"
            "- Bu modda 'Bu bilgi mevcut değil.' yazma.\n"
            "\n"
            "KURAL 3 — Mesaj hem otel hem otel dışı içeriyorsa:\n"
            "- Otel dışı kısmı kısaca yönlendir, otel kısmını kurallara göre yanıtla.\n"
            "<|eot_id|>"
        )

        user_content = ""
        if context:
            user_content += f"Otel Bilgileri:\n{context}\n\n"
        user_content += f"Soru: {instruction}"

        user = (
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_content}\n"
            "<|eot_id|>"
        )

        assistant = (
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{output}\n"
            "<|eot_id|>"
        )

        return system + user + assistant

    def prepare_dataset(self, examples: List[Dict[str, str]]) -> Dataset:
        print("📊 Dataset hazırlanıyor...\n")
        texts = [self._format_prompt(ex) for ex in examples]

        encodings = self.tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

        dataset = Dataset.from_dict(
            {
                "input_ids": encodings["input_ids"],
                "attention_mask": encodings["attention_mask"],
            }
        )
        print(f"✅ Dataset hazır: {len(dataset)} örnek\n")
        return dataset

    def train(self, train_dataset: Dataset, output_dir: str = OUTPUT_DIR):
        print("=" * 80)
        print("🚀 EĞİTİM BAŞLIYOR")
        print("=" * 80)
        print(f"📂 Output: {output_dir}")
        print(f"📊 Örnek sayısı: {len(train_dataset)}")
        print(f"⚙️  Batch: {BATCH_SIZE} | Grad Accum: {GRAD_ACCUM}")
        print(f"📏 Max Length: {MAX_LENGTH}")
        print(f"🎯 Epochs: 1")
        print("=" * 80)
        print()

        os.makedirs(output_dir, exist_ok=True)

        use_bf16 = torch.cuda.is_bf16_supported()

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=1,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=2e-4,
            bf16=use_bf16,
            fp16=not use_bf16,
            gradient_checkpointing=True,
            logging_steps=10,
            save_strategy="steps",
            save_steps=500,
            save_total_limit=2,
            warmup_steps=50,
            report_to="none",
            logging_dir=os.path.join(output_dir, "logs"),
            optim="paged_adamw_8bit",
            dataloader_pin_memory=True,
            group_by_length=True,
        )

        data_collator = DataCollatorForLanguageModeling(
            self.tokenizer,
            mlm=False,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
        )

        print("🎯 Eğitim başladı...\n")
        trainer.train()

        print("\n💾 Model kaydediliyor...")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print("✅ Eğitim tamamlandı.\n")


def main():
    processor = HotelDataProcessor(HOTELS_PATH)
    examples = processor.save_training_data(TRAINING_DATA_FILE)

    trainer = HotelLLMTrainer(MODEL_NAME)
    trainer.load_model()
    trainer.setup_lora()
    dataset = trainer.prepare_dataset(examples)
    trainer.train(dataset, OUTPUT_DIR)


if __name__ == "__main__":
    main()
