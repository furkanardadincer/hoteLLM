# hoteLLM Evaluation Pack (v1)

Bu paket, **prepared KB (hotel_kb_v2.jsonl)** üstünden otomatik **ground truth** üretir ve bir "runner" üzerinden sistem çıktısını ölçer.

## 1) Ground Truth üretimi

```bash
python build_ground_truth_v1.py \
  --kb /mnt/c/Users/user/dev/hoteLLM/prepared/hotel_kb_v2.jsonl \
  --out ground_truth.jsonl \
  --seed 42 \
  --max-hotels 239 \
  --per-hotel 3
```

Üretilen `ground_truth.jsonl` içinde her satır bir test örneğidir.

## 2) Değerlendirme

### A) Senin mevcut rule-based prepared chat (v9_1) ile
`evaluate_v1.py`, senin chat dosyanı import ederek çalışabilir.

```bash
python evaluate_v1.py \
  --ground-truth ground_truth.jsonl \
  --runner prepared_chat \
  --prepared-chat /mnt/c/Users/user/dev/hoteLLM/otellm/11_rag_chat_test_prepared_v9_1.py \
  --kb /mnt/c/Users/user/dev/hoteLLM/prepared/hotel_kb_v2.jsonl \
  --out results.jsonl
```

### B) Kendi LLM/RAG pipeline’ına bağlama
Runner olarak `python_module:function` formatında bir fonksiyon ver:

```bash
python evaluate_v1.py \
  --ground-truth ground_truth.jsonl \
  --runner mypkg.my_runner:run_query \
  --out results.jsonl
```

Bu fonksiyon şu iki formdan birini döndürebilir:

- `str` (sadece cevap)
- `dict`:
  - `{"answer": "...", "retrieved_doc_ids": ["123","456"]}`  (retrieval metrikleri için)

## 3) Human eval şablonu
`human_eval_template.csv` dosyasını doldur:
- relevance_1_5
- faithfulness_1_5
- helpfulness_1_5
- notes

Sonra `evaluate_v1.py` içine `--human-eval human_eval_filled.csv` vererek özet alabilirsin.

## Notlar
- Paket **opsiyonel** metrikleri otomatik algılar:
  - `rouge_score` varsa ROUGE-L
  - `nltk` varsa BLEU/METEOR
  - `bert_score` varsa BERTScore
Yoksa kırılmaz, "skipped" yazar.
