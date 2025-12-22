# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# ---- optional faiss ----
try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def safe_get(d: Dict[str, Any], *keys: str, default=None):
    cur: Any = d
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def is_e5(model_id: str) -> bool:
    mid = (model_id or "").lower()
    return "e5" in mid


def mean_pool(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    # last_hidden: [B, T, H], attn_mask: [B, T]
    mask = attn_mask.unsqueeze(-1).to(last_hidden.dtype)  # [B, T, 1]
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


@torch.no_grad()
def embed_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: List[str],
    batch_size: int,
    max_length: int,
    device: str,
    e5_prefix: str | None = None,
) -> np.ndarray:
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        if e5_prefix:
            chunk = [f"{e5_prefix}{t}" for t in chunk]

        tok = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tok = {k: v.to(device) for k, v in tok.items()}

        out = model(**tok)
        pooled = mean_pool(out.last_hidden_state, tok["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs.append(pooled.detach().cpu().float().numpy())
    return np.vstack(embs)


def build_passage(doc: Dict[str, Any]) -> str:
    # KB doc yapın esnek olsun
    did = doc.get("doc_id")
    title = doc.get("title") or doc.get("hotel_name") or doc.get("name") or f"doc_{did}"
    text = doc.get("text") or doc.get("content") or ""

    # Başlık + içerik: retrieval için genelde iyi çalışır
    passage = f"{title}\n{text}".strip()
    return passage


def extract_query_and_gold(obj: Dict[str, Any]) -> Tuple[str, List[int]]:
    q = (obj.get("question") or obj.get("query") or obj.get("instruction") or "").strip()
    gold = obj.get("gold_doc_ids") or obj.get("gold") or obj.get("doc_ids") or []
    if isinstance(gold, (int, str)):
        try:
            gold = [int(gold)]
        except Exception:
            gold = []
    if isinstance(gold, list):
        out = []
        for x in gold:
            try:
                out.append(int(x))
            except Exception:
                pass
        gold = out
    else:
        gold = []
    return q, gold


def recall_at_k(pred: List[int], gold: List[int], k: int) -> float:
    if not gold:
        return 0.0
    top = set(pred[:k])
    hit = any(g in top for g in gold)
    return 1.0 if hit else 0.0


def precision_at_k(pred: List[int], gold: List[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = pred[:k]
    if not top:
        return 0.0
    gset = set(gold)
    return sum(1 for x in top if x in gset) / float(k)


def mrr_at_k(pred: List[int], gold: List[int], k: int) -> float:
    gset = set(gold)
    for rank, did in enumerate(pred[:k], start=1):
        if did in gset:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(pred: List[int], gold: List[int], k: int) -> float:
    # binary relevance
    gset = set(gold)
    dcg = 0.0
    for i, did in enumerate(pred[:k], start=1):
        rel = 1.0 if did in gset else 0.0
        if rel:
            dcg += 1.0 / math.log2(i + 1)

    # ideal: first |gold| items are relevant
    ideal_rels = [1.0] * min(len(gold), k)
    idcg = 0.0
    for i, rel in enumerate(ideal_rels, start=1):
        idcg += rel / math.log2(i + 1)

    return dcg / idcg if idcg > 0 else 0.0


def cmd_build(args):
    prepared = Path(args.prepared_dir)
    kb_path = prepared / args.kb_jsonl

    kb = load_jsonl(kb_path)
    if not kb:
        raise ValueError(f"KB boş: {kb_path}")

    doc_ids = []
    passages = []
    for d in kb:
        if "doc_id" not in d:
            continue
        try:
            did = int(d["doc_id"])
        except Exception:
            continue
        doc_ids.append(did)
        passages.append(build_passage(d))

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[INFO] device={device} faiss={HAS_FAISS}")

    tokenizer = AutoTokenizer.from_pretrained(args.embed_model)
    model = AutoModel.from_pretrained(args.embed_model)
    model.to(device)
    model.eval()

    pfx = "passage: " if is_e5(args.embed_model) else None
    X = embed_texts(
        model=model,
        tokenizer=tokenizer,
        texts=passages,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
        e5_prefix=pfx,
    ).astype("float32")

    out_dir = prepared / "retriever" / args.embed_model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "kb_emb.npy", X)
    (out_dir / "doc_ids.json").write_text(json.dumps(doc_ids, ensure_ascii=False), encoding="utf-8")

    if HAS_FAISS:
        dim = X.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(X)
        faiss.write_index(index, str(out_dir / "index.faiss"))
        print(f"[OK] FAISS index: {out_dir/'index.faiss'} (docs={len(doc_ids)}, dim={dim})")
    else:
        print("[WARN] faiss yok. Yine de kb_emb.npy + doc_ids.json yazıldı (eval için numpy brute-force kullanacağım).")

    print(f"[OK] out_dir: {out_dir}")


def search_topk(
    q_emb: np.ndarray,
    kb_emb: np.ndarray,
    doc_ids: List[int],
    topk: int,
) -> List[int]:
    # cosine sim (embeddings normalized): inner product = cosine
    sims = kb_emb @ q_emb.T  # [N, 1]
    sims = sims.reshape(-1)
    idx = np.argpartition(-sims, min(topk, len(sims)-1))[:topk]
    idx = idx[np.argsort(-sims[idx])]
    return [doc_ids[i] for i in idx.tolist()]


def cmd_eval(args):
    prepared = Path(args.prepared_dir)
    out_dir = prepared / "retriever" / args.embed_model.replace("/", "__")

    kb_emb = np.load(out_dir / "kb_emb.npy").astype("float32")
    doc_ids = json.loads((out_dir / "doc_ids.json").read_text(encoding="utf-8"))

    gt_path = prepared / args.gt_retrieval_jsonl
    gt = load_jsonl(gt_path)
    if not gt:
        raise ValueError(f"GT boş: {gt_path}")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[INFO] device={device} faiss={HAS_FAISS}")

    tokenizer = AutoTokenizer.from_pretrained(args.embed_model)
    model = AutoModel.from_pretrained(args.embed_model)
    model.to(device)
    model.eval()

    q_texts = []
    golds = []
    for obj in gt:
        q, g = extract_query_and_gold(obj)
        if not q or not g:
            continue
        q_texts.append(q)
        golds.append(g)

    if not q_texts:
        raise ValueError("GT içinden query+gold çıkarılamadı (alan adları farklı olabilir).")

    q_pfx = "query: " if is_e5(args.embed_model) else None
    Q = embed_texts(
        model=model,
        tokenizer=tokenizer,
        texts=q_texts,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
        e5_prefix=q_pfx,
    ).astype("float32")

    topk_max = max(args.ks)
    preds_all = []
    if HAS_FAISS and (out_dir / "index.faiss").exists():
        index = faiss.read_index(str(out_dir / "index.faiss"))
        D, I = index.search(Q, topk_max)  # I: [n, topk]
        for row in I:
            preds_all.append([doc_ids[i] for i in row.tolist()])
    else:
        for i in range(Q.shape[0]):
            preds_all.append(search_topk(Q[i:i+1], kb_emb, doc_ids, topk_max))

    # metrics
    metrics = {}
    for k in args.ks:
        r = np.mean([recall_at_k(p, g, k) for p, g in zip(preds_all, golds)])
        pr = np.mean([precision_at_k(p, g, k) for p, g in zip(preds_all, golds)])
        mrr = np.mean([mrr_at_k(p, g, k) for p, g in zip(preds_all, golds)])
        ndcg = np.mean([ndcg_at_k(p, g, k) for p, g in zip(preds_all, golds)])
        metrics[k] = {"recall": float(r), "precision": float(pr), "mrr": float(mrr), "ndcg": float(ndcg)}

    print("\n================ RETRIEVAL METRICS ================")
    print(f"embed_model: {args.embed_model}")
    print(f"queries: {len(q_texts)}  docs: {len(doc_ids)}")
    for k in args.ks:
        m = metrics[k]
        print(f"@{k:>2}  Recall={m['recall']:.4f}  Prec={m['precision']:.4f}  MRR={m['mrr']:.4f}  nDCG={m['ndcg']:.4f}")
    print("===================================================\n")

    # show fails
    if args.show_fails > 0:
        shown = 0
        for q, g, p in zip(q_texts, golds, preds_all):
            if recall_at_k(p, g, k=min(5, topk_max)) == 0.0:
                print("---- FAIL (no hit in top5) ----")
                print("Q:", q)
                print("gold:", g)
                print("pred_top5:", p[:5])
                shown += 1
                if shown >= args.show_fails:
                    break

    # save
    if args.save_json:
        out = {
            "embed_model": args.embed_model,
            "ks": args.ks,
            "metrics": metrics,
        }
        (out_dir / "retrieval_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] saved: {out_dir/'retrieval_metrics.json'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_build = sub.add_parser("build")
    ap_build.add_argument("--prepared-dir", required=True)
    ap_build.add_argument("--kb-jsonl", default="hotel_kb.jsonl")
    ap_build.add_argument("--embed-model", default="intfloat/multilingual-e5-base")
    ap_build.add_argument("--batch-size", type=int, default=64)
    ap_build.add_argument("--max-length", type=int, default=512)
    ap_build.add_argument("--cpu", action="store_true")

    ap_eval = sub.add_parser("eval")
    ap_eval.add_argument("--prepared-dir", required=True)
    ap_eval.add_argument("--gt-retrieval-jsonl", default="ground_truth_retrieval_v2.jsonl")
    ap_eval.add_argument("--embed-model", default="intfloat/multilingual-e5-base")
    ap_eval.add_argument("--batch-size", type=int, default=128)
    ap_eval.add_argument("--max-length", type=int, default=256)
    ap_eval.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    ap_eval.add_argument("--show-fails", type=int, default=5)
    ap_eval.add_argument("--save-json", action="store_true")
    ap_eval.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
