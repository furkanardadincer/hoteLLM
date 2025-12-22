# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import inspect
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def print_cuda_info():
    print(f"[CUDA] available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[CUDA] device={torch.cuda.get_device_name(0)}")
        print(f"[CUDA] bf16_supported={torch.cuda.is_bf16_supported()}")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def to_text(example: Dict[str, Any], tokenizer: AutoTokenizer) -> str:
    """
    Supports common SFT JSONL formats:
      - {"messages":[{"role":"system","content":"..."}, {"role":"user","content":"..."}, {"role":"assistant","content":"..."}]}
      - {"prompt":"...","completion":"..."}
      - {"instruction":"...","output":"..."} or {"input":"...","output":"..."}
      - {"text":"..."}  (already built)
    """
    if "text" in example and isinstance(example["text"], str) and example["text"].strip():
        return example["text"].strip()

    if "messages" in example and isinstance(example["messages"], list) and len(example["messages"]) > 0:
        try:
            return tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            ).strip()
        except Exception:
            # fallback: simple join
            parts = []
            for m in example["messages"]:
                role = (m.get("role") or "").strip()
                content = (m.get("content") or "").strip()
                if role and content:
                    parts.append(f"{role.upper()}: {content}")
            return "\n".join(parts).strip()

    # prompt+completion
    if "prompt" in example and "completion" in example:
        p = (example.get("prompt") or "").strip()
        c = (example.get("completion") or "").strip()
        if p and c:
            return (p + "\n" + c).strip()

    # instruction/output or input/output
    instr = (example.get("instruction") or example.get("input") or "").strip()
    out = (example.get("output") or "").strip()
    if instr and out:
        # chat-like formatting
        msgs = [
            {"role": "system", "content": "Sen Türkçe cevap veren bir otel asistanısın. Sadece verilen bağlama göre cevap ver."},
            {"role": "user", "content": instr},
            {"role": "assistant", "content": out},
        ]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False).strip()
        except Exception:
            return f"USER: {instr}\nASSISTANT: {out}".strip()

    # last resort
    return json.dumps(example, ensure_ascii=False)


def make_training_args(**kwargs):
    """
    transformers sürüm farkı:
      - eski: evaluation_strategy
      - yeni: eval_strategy
    """
    sig = inspect.signature(TrainingArguments.__init__)
    params = sig.parameters

    # normalize: caller can pass eval_strategy
    if "evaluation_strategy" in params and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if "eval_strategy" in params and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")

    return TrainingArguments(**kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--base-model", required=True)

    ap.add_argument("--use-4bit", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=1024)

    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)

    # shorten knobs
    ap.add_argument("--max-steps", type=int, default=0, help="0 => disabled, else run only this many optimizer steps")
    ap.add_argument("--train-limit", type=int, default=0, help="0 => full, else first N examples")
    ap.add_argument("--val-limit", type=int, default=0, help="0 => full, else first N examples")

    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--eval-steps", type=int, default=200)

    ap.add_argument("--out-dir", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print_cuda_info()

    prepared_dir = Path(args.prepared_dir)
    train_path = prepared_dir / "sft" / "sft_train.jsonl"
    val_path = prepared_dir / "sft" / "sft_val.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Train JSONL not found: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Val JSONL not found: {val_path}")

    # output dir
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = prepared_dir / "models" / "sft_qlora"
    out_dir.mkdir(parents=True, exist_ok=True)

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # dataset load (HF datasets)
    data_files = {"train": str(train_path), "validation": str(val_path)}
    ds = load_dataset("json", data_files=data_files)

    if args.train_limit and len(ds["train"]) > args.train_limit:
        ds["train"] = ds["train"].select(range(args.train_limit))
    if args.val_limit and len(ds["validation"]) > args.val_limit:
        ds["validation"] = ds["validation"].select(range(args.val_limit))

    # build "text" column (robust)
    def map_to_text(ex):
        return {"text": to_text(ex, tokenizer)}

    ds = ds.map(map_to_text, remove_columns=[c for c in ds["train"].column_names if c != "text"])

    # tokenize
    def tok_fn(batch):
        tok = tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_seq_len,
            padding=False,
        )
        return tok

    ds_tok = ds.map(tok_fn, batched=True, remove_columns=["text"])

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # model load (QLoRA 4bit)
    bnb_config = None
    if args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )

    # show device map (CPU offload varsa gör)
    if hasattr(model, "hf_device_map"):
        print("[DEVICE_MAP]", model.hf_device_map)

    # prepare for kbit + LoRA
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    # print trainable params
    try:
        model.print_trainable_parameters()
    except Exception:
        pass

    # precision
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and (not bf16)

    max_steps = args.max_steps if args.max_steps and args.max_steps > 0 else -1

    training_args = make_training_args(
        output_dir=str(out_dir),
        seed=args.seed,

        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,

        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,

        num_train_epochs=(args.epochs if max_steps == -1 else 1.0),
        max_steps=max_steps,

        logging_steps=args.logging_steps,
        save_steps=args.save_steps,

        # eval strategy compatibility handled in make_training_args
        eval_strategy="steps",
        eval_steps=args.eval_steps,

        save_total_limit=2,
        report_to=[],

        bf16=bf16,
        fp16=fp16,

        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if args.use_4bit else "adamw_torch",

        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("[TRAIN] starting...")
    trainer.train()
    print("[TRAIN] done.")

    # save adapter + tokenizer
    save_dir = out_dir / "adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"[OK] saved adapter: {save_dir}")


if __name__ == "__main__":
    main()
