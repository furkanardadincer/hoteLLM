#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json
from pathlib import Path

# pip install evaluate bert-score rouge-score
import evaluate

def load_sft_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def get_user_assistant(messages):
    user = None
    assistant = None
    for m in messages:
        if m.get("role") == "user":
            user = m.get("content","")
        if m.get("role") == "assistant":
            assistant = m.get("content","")
    return user, assistant

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--split", default="val", choices=["val","train"])
    ap.add_argument("--max-n", type=int, default=200)
    args = ap.parse_args()

    prepared = Path(args.prepared_dir)
    sft_path = prepared / "sft" / ("sft_val.jsonl" if args.split=="val" else "sft_train.jsonl")
    if not sft_path.exists():
        raise SystemExit(f"Missing: {sft_path}")

    rows = load_sft_jsonl(sft_path)[:args.max_n]

    preds = []
    refs = []
    for r in rows:
        msgs = r.get("messages") or []
        u, a = get_user_assistant(msgs)
        if u is None or a is None:
            continue
        # burada "gold assistant" = referans cevap
        # model cevabını üretip preds'e koyman gerekir (istersen ben bunu da entegre ederim)
        # şimdilik baseline: eğitim verisindeki assistant'ı referansla aynı alıyoruz
        preds.append(a)
        refs.append(a)

    rouge = evaluate.load("rouge")
    bert = evaluate.load("bertscore")

    rouge_res = rouge.compute(predictions=preds, references=refs, rouge_types=["rougeL"])
    bert_res = bert.compute(predictions=preds, references=refs, lang="tr")

    print("ROUGE-L:", float(rouge_res["rougeL"]))
    print("BERTScore(F1):", sum(bert_res["f1"]) / len(bert_res["f1"]))

if __name__ == "__main__":
    main()


# python 12_eval_generation.py \
#   --prepared-dir /mnt/c/Users/user/dev/hoteLLM/prepared \
#   --split val \
#   --max-n 200 
