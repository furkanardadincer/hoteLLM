"""
Otel LLM RAG + Fine-tuning Sistemi
- 239 TripAdvisor otel JSON'ları
- Llama 3.1 8B model
- QLoRA 4-bit fine-tuning
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:128")

import json
import glob
from typing import List, Dict, Any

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


def auto_settings():
    if VRAM_GB < 10:
        return 256, 1, 16  # max_len, batch_size, grad_accum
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

        amenities = hotel.get("amenities", [])
        if amenities:
            parts.append("Olanaklar: " + ", ".join(amenities[:15]))

        desc = hotel.get("description", "")
        if desc:
            desc_clean = desc.replace("\n", " ").strip()
            if len(desc_clean) > 350:
                desc_clean = desc_clean[:350] + "..."
            parts.append(f"Açıklama: {desc_clean}")

        subratings = hotel.get("subratings", {})
        if subratings:
            sr_list = []
            for sr in subratings.values():
                n = sr.get("localized_name")
                v = sr.get("value")
                if n and v:
                    sr_list.append(f"{n}: {v}/5.0")
            if sr_list:
                parts.append("Alt Puanlar: " + ", ".join(sr_list[:6]))

        reviews = hotel.get("reviews", [])
        if reviews:
            parts.append("Müşteri Yorumları:")
            for i, rev in enumerate(reviews[:2], 1):
                title = rev.get("title", "")
                text = rev.get("text", "")
                r = rev.get("rating", 0)
                if text:
                    t = text.replace("\n", " ").strip()
                    if len(t) > 120:
                        t = t[:120] + "..."
                    parts.append(f"{i}. ({r}/5) {title}: {t}")

        return "\n".join(parts)

    def create_training_examples(self) -> List[Dict[str, str]]:
        examples: List[Dict[str, str]] = []
        print("🔨 Eğitim örnekleri oluşturuluyor...")

        for idx, hotel in enumerate(self.hotels, 1):
            name = self._get(hotel, "name", default="Bilinmeyen Otel")
            ctx = self._create_context(hotel)

            city = self._get(hotel, "address", "city")
            country = self._get(hotel, "address", "country")
            address = self._get(hotel, "address", "address_string")
            rating = hotel.get("rating")
            review_count = hotel.get("review_count", 0)
            amenities = hotel.get("amenities", [])
            reviews = hotel.get("reviews", [])
            subratings = hotel.get("subratings", {})
            ranking = self._get(hotel, "ranking", "ranking_string")
            desc = hotel.get("description", "")

            # 1) Genel bilgi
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
                "output": summary + (f" Otelde {', '.join(amenities[:5])} gibi olanaklar bulunmaktadır." if amenities else ""),
            })

            if desc:
                d = desc.replace("\n", " ").strip()
                if len(d) > 500:
                    d = d[:500] + "..."
                examples.append({
                    "instruction": f"{name} hakkında detaylı bilgi verir misin?",
                    "context": ctx,
                    "output": d,
                })

            if rating:
                examples.append({
                    "instruction": f"{name} iyi bir otel mi?",
                    "context": ctx,
                    "output": (
                        f"{name}, {rating}/5.0 puan ile {review_count} müşteri tarafından değerlendirilmiş. " +
                        ("Ortalama üstü bir otel." if rating >= 4.0 else "Ortalama bir otel." if rating >= 3.0 else "Ortalama altı bir otel.")
                    ),
                })

            # Konum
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

            # Puan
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
                    "instruction": f"{name} müşteri puanı nedir?",
                    "context": ctx,
                    "output": f"Müşteriler tarafından {rating}/5.0 puan verilmiştir ({review_count} değerlendirme).",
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

            # Olanaklar
            if amenities:
                examples.append({
                    "instruction": f"{name} olanakları neler?",
                    "context": ctx,
                    "output": f"{name}'de şu olanaklar bulunmaktadır: {', '.join(amenities[:12])}",
                })
                examples.append({
                    "instruction": f"{name}'de hangi imkanlar var?",
                    "context": ctx,
                    "output": f"Otelde {', '.join(amenities[:10])} gibi olanaklar mevcuttur.",
                })

                am_lower = [a.lower() for a in amenities]
                if any("pool" in a or "havuz" in a for a in am_lower):
                    examples.append({
                        "instruction": f"{name}'de havuz var mı?",
                        "context": ctx,
                        "output": "Evet, havuz bulunmaktadır.",
                    })
                if any("wifi" in a or "internet" in a for a in am_lower):
                    examples.append({
                        "instruction": f"{name}'de wifi var mı?",
                        "context": ctx,
                        "output": "Evet, internet bağlantısı mevcuttur.",
                    })

            # Yorumlar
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

            for sr in subratings.values():
                sr_name = sr.get("name", "")
                sr_value = sr.get("value", "")
                if not sr_value:
                    continue
                if sr_name == "rate_value":
                    examples.append({
                        "instruction": f"{name} fiyat performans açısından nasıl?",
                        "context": ctx,
                        "output": f"Fiyat-performans açısından {sr_value}/5.0 puan almıştır.",
                    })
                elif sr_name == "rate_cleanliness":
                    examples.append({
                        "instruction": f"{name} temizlik açısından nasıl?",
                        "context": ctx,
                        "output": f"Temizlik açısından {sr_value}/5.0 puan almıştır.",
                    })
                    examples.append({
                        "instruction": f"{name} temiz mi?",
                        "context": ctx,
                        "output": f"Temizlik puanı {sr_value}/5.0'dir.",
                    })
                elif sr_name == "rate_service":
                    examples.append({
                        "instruction": f"{name} servis kalitesi nasıl?",
                        "context": ctx,
                        "output": f"Servis kalitesi {sr_value}/5.0 puan almıştır.",
                    })
                elif sr_name == "rate_location":
                    examples.append({
                        "instruction": f"{name} konum olarak nasıl?",
                        "context": ctx,
                        "output": f"Konum açısından {sr_value}/5.0 puan almıştır.",
                    })
                elif sr_name == "rate_room":
                    examples.append({
                        "instruction": f"{name} odaları nasıl?",
                        "context": ctx,
                        "output": f"Oda kalitesi {sr_value}/5.0 puan almıştır.",
                    })
                elif sr_name == "rate_sleep":
                    examples.append({
                        "instruction": f"{name} uyku kalitesi nasıl?",
                        "context": ctx,
                        "output": f"Uyku kalitesi {sr_value}/5.0 puan almıştır.",
                    })

            # Anti-hallucination
            missing_info = [
                ("telefon numarası", hotel.get("phone")),
                ("web sitesi", hotel.get("website")),
                ("check-in saati", hotel.get("check_in_time")),
                ("check-out saati", hotel.get("check_out_time")),
                ("fiyat bilgisi", hotel.get("price")),
            ]
            for label, value in missing_info[:2]:
                if not value:
                    examples.append({
                        "instruction": f"{name} {label} nedir?",
                        "context": ctx,
                        "output": "Bu bilgi veride mevcut değil.",
                    })

            if city and rating:
                examples.append({
                    "instruction": f"{city}'de hangi otel önerirsin?",
                    "context": ctx,
                    "output": (
                        f"{name}, {city}'de {rating}/5.0 puan ile iyi bir seçenektir."
                        if rating >= 3.5
                        else f"{name}, {city}'de {rating}/5.0 puan almış bir oteldir."
                    ),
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
        context = example.get("context", "").strip()
        instruction = example.get("instruction", "").strip()
        output = example.get("output", "").strip()

        system = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Sen Türkçe konuşan bir asistansın.\n"
            "\n"
            "İki modu ayırt et:\n"
            "1) Günlük konuşma (selamlaşma, teşekkür, hal-hatır sorma, vedalaşma vb.):\n"
            "   - Kısa, kibar ve doğal cevap ver.\n"
            "   - Bu modda 'Bu bilgi veride mevcut değil.' deme.\n"
            "\n"
            "2) Otel soruları (otel hakkında bilgi, puan, adres, olanak, yorum sayısı vb.):\n"
            "   - Sadece verilen otel verisine dayan.\n"
            "   - Cevapların daima kısa ve net olsun.\n"
            "   - Veride olmayan bilgi sorulursa tam olarak şunu yaz: 'Bu bilgi veride mevcut değil.'\n"
            "   - Yeni otel ismi, telefon, web sitesi, e-posta uydurma.\n"
            "\n"
            "Eğer kullanıcının mesajı hem günlük konuşma hem de otel sorusu içeriyorsa:\n"
            "   - Önce günlük konuşmayı kısaca yanıtla, ardından otel kısmını kurallara göre yanıtla.\n"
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
        print(f"🎯 Epochs: 3")
        print("=" * 80)
        print()

        os.makedirs(output_dir, exist_ok=True)

        use_bf16 = torch.cuda.is_bf16_supported()

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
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
