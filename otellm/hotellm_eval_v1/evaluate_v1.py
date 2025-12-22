# evaluate_v1.py
# -*- coding: utf-8 -*-
"""
ground_truth.jsonl + runner -> results.jsonl + summary

Runner seçenekleri:
- "prepared_chat": --prepared-chat <path> --kb <path> ile engine import edilir.
- "module:function": dışarıdan run_query(q)->str or dict

Retrieval metrikleri:
- Runner dict döndürürse ve 'retrieved_doc_ids' sağlarsa: Recall@k, Precision@k, MRR, nDCG (binary relevance)

Generator metrikleri:
- ROUGE-L (rouge_score varsa)
- BLEU/METEOR (nltk varsa)
- BERTScore (bert_score varsa)
- Basit "faithfulness checks": rating/review_count/amenity yes-no

Not: Kurallar / formatlar kendi sistemine göre genişletilebilir.
"""

from __future__ import annotations
import argparse, json, os, re, math, importlib
from typing import Any, Dict, List, Optional

# -------- Optional metrics deps --------
_HAS_ROUGE = False
_HAS_NLTK = False
_HAS_BERTSCORE = False

try:
    from rouge_score import rouge_scorer
    _HAS_ROUGE = True
except Exception:
    rouge_scorer = None

try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score
    _HAS_NLTK = True
except Exception:
    nltk = None
    sentence_bleu = None
    meteor_score = None
    SmoothingFunction = None

try:
    from bert_score import score as bert_score_fn
    _HAS_BERTSCORE = True
except Exception:
    bert_score_fn = None

# -------- Utils --------
def norm_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def safe_list(x) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(i) for i in x]
    return [str(x)]

def safe_list_or_none(x) -> Optional[List[str]]:
    """dict çıktıdan retrieval gelmezse None döndür (metrikleri None bırakmak için)."""
    if x is None:
        return None
    if isinstance(x, list):
        return [str(i) for i in x]
    return [str(x)]

# -------- Retrieval metrics --------
def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if not relevant:
        return 0.0
    r = set(relevant)
    got = set(retrieved[:k])
    return len(got & r) / len(r)

def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if k <= 0:
        return 0.0
    got = retrieved[:k]
    if not got:
        return 0.0
    r = set(relevant)
    return sum(1 for x in got if x in r) / len(got)

def mrr(retrieved: List[str], relevant: List[str]) -> float:
    r = set(relevant)
    for i, x in enumerate(retrieved, start=1):
        if x in r:
            return 1.0 / i
    return 0.0

def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    r = set(relevant)

    def dcg(lst):
        s = 0.0
        for i, x in enumerate(lst[:k], start=1):
            rel = 1.0 if x in r else 0.0
            if rel > 0:
                s += rel / math.log2(i + 1)
        return s

    ideal = min(len(r), k)
    if ideal == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal + 1))
    return dcg(retrieved) / idcg

# -------- Generator metrics --------
def rouge_l_f1(pred: str, ref: str) -> Optional[float]:
    if not ref.strip():
        return None
    if _HAS_ROUGE:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(ref, pred)
        return float(scores["rougeL"].fmeasure)
    # fallback: simple LCS-based F1 (token level)
    pt = pred.split()
    rt = ref.split()
    if not pt or not rt:
        return 0.0
    n, m = len(pt), len(rt)
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            cur = dp[j]
            if pt[i - 1] == rt[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[m]
    prec = lcs / n
    rec = lcs / m
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def bleu(pred: str, ref: str) -> Optional[float]:
    if not ref.strip() or not _HAS_NLTK:
        return None
    ch = SmoothingFunction().method1
    return float(sentence_bleu([ref.split()], pred.split(), smoothing_function=ch))

def meteor(pred: str, ref: str) -> Optional[float]:
    if not ref.strip() or not _HAS_NLTK:
        return None
    return float(meteor_score([ref.split()], pred.split()))

def bertscore_f1(pred: str, ref: str, lang: str = "tr") -> Optional[float]:
    if not ref.strip() or not _HAS_BERTSCORE:
        return None
    P, R, F = bert_score_fn([pred], [ref], lang=lang, verbose=False)
    return float(F[0])

# -------- Faithfulness checks (basic) --------
RATING_RE_1 = re.compile(r"([1-5](?:[.,]\d))\s*/\s*5(?:\.0)?", re.IGNORECASE)
RATING_RE_2 = re.compile(r"(?:puan|rating)\s*[:\-]?\s*([1-5](?:[.,]\d)?)", re.IGNORECASE)

COUNT_RE_1 = re.compile(r"(\d{1,7})\s*(?:degerlendirme|değerlendirme|yorum)\b", re.IGNORECASE)
COUNT_RE_2 = re.compile(r"(?:yorum|degerlendirme|değerlendirme)(?:\s*sayisi|\s*sayısı)?\s*[:\-]?\s*(\d{1,7})\b", re.IGNORECASE)

def extract_rating(answer: str) -> Optional[float]:
    a = (answer or "").strip()
    m = RATING_RE_1.search(a) or RATING_RE_2.search(a)
    if not m:
        return None
    try:
        val = m.group(1).replace(",", ".")
        return float(val)
    except Exception:
        return None

def extract_review_count(answer: str) -> Optional[int]:
    a = (answer or "").strip().lower()
    m = COUNT_RE_1.search(a) or COUNT_RE_2.search(a)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None

def has_unknown(answer: str) -> bool:
    return "bu bilgi veride mevcut değil" in (answer or "").lower()

def faithfulness_score(example: Dict[str, Any], answer: str) -> Optional[float]:
    qtype = example.get("query_type")
    exp = example.get("expected_struct") or {}

    if qtype in {"list_filter"}:
        return None

    if qtype == "single_fact":
        ok = 0
        total = 0

        if "rating" in exp:
            total += 1
            er = exp.get("rating")
            ar = extract_rating(answer)
            if er is None:
                ok += 1 if has_unknown(answer) else 0
            else:
                try:
                    er_f = float(er)
                    ok += 1 if (ar is not None and abs(ar - er_f) <= 0.05) else 0
                except Exception:
                    ok += 0

        if "review_count" in exp:
            total += 1
            ec = exp.get("review_count")
            ac = extract_review_count(answer)
            if ec is None:
                ok += 1 if has_unknown(answer) else 0
            else:
                try:
                    ec_i = int(ec)
                    ok += 1 if (ac is not None and int(ac) == ec_i) else 0
                except Exception:
                    ok += 0

        return (ok / total) if total else None

    if qtype == "amenity_yesno":
        present = bool(exp.get("amenity_present"))
        ans_low = (answer or "").lower()
        if present:
            return 1.0 if ("evet" in ans_low and "bu bilgi veride mevcut değil" not in ans_low) else 0.0
        else:
            return 1.0 if ("bu bilgi veride mevcut değil" in ans_low) else 0.0

    return None

# -------- Runner loading --------
def load_runner(args) -> Any:
    if args.runner == "prepared_chat":
        if not args.prepared_chat or not args.kb:
            raise SystemExit("--runner prepared_chat için --prepared-chat ve --kb zorunlu.")

        import importlib.util
        import sys

        spec = importlib.util.spec_from_file_location("prepared_chat_mod", args.prepared_chat)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)  # type: ignore

        docs = mod.load_kb_jsonl(args.kb)
        chat = mod.PreparedHotelChat(docs)

        def run_query(q: str, state=None):
            if state is None:
                state = mod.SessionState(last_page_size=args.page_size)

            try:
                setattr(state, "_last_query_raw", q)
            except Exception:
                pass

            ans = chat.answer(q, state)
            if isinstance(ans, dict):
                ans = ans.get("answer", "") if ans else ""

            # ✅ en sağlam kaynak: state.last_retrieved_doc_ids
            retrieved = []
            try:
                ids0 = getattr(state, "last_retrieved_doc_ids", None)
                if isinstance(ids0, list):
                    retrieved = [str(x) for x in ids0 if str(x)]
            except Exception:
                retrieved = []

            return {
                "answer": str(ans),
                "retrieved_doc_ids": retrieved[:5],
                "state": state,
            }

        return run_query

    if ":" not in args.runner:
        raise SystemExit("Runner formatı: prepared_chat veya package.module:function")
    mod_name, fn_name = args.runner.split(":", 1)
    m = importlib.import_module(mod_name)
    fn = getattr(m, fn_name, None)
    if not callable(fn):
        raise SystemExit(f"Runner fonksiyonu bulunamadı/callable değil: {args.runner}")
    return fn

# -------- Main --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ground-truth", required=True)
    ap.add_argument("--runner", required=True, help="prepared_chat veya module:function")
    ap.add_argument("--prepared-chat", default="", help="chat py path (runner=prepared_chat)")
    ap.add_argument("--kb", default="", help="prepared kb jsonl path (runner=prepared_chat)")
    ap.add_argument("--page-size", type=int, default=5)
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--human-eval", default="", help="optional human eval CSV (filled)")
    ap.add_argument("--lang", default="tr", help="BERTScore lang")
    ap.add_argument("--debug-list-filter", action="store_true", help="list_filter örneklerinde debug yazdır")
    args = ap.parse_args()

    runner = load_runner(args)

    # Load GT
    gt: List[Dict[str, Any]] = []
    with open(args.ground_truth, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            gt.append(json.loads(line))

    # Optional human eval
    human = {}
    if args.human_eval and os.path.exists(args.human_eval):
        import csv
        with open(args.human_eval, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                human[row.get("qid", "")] = row

    results = []
    state = None  # persisted dialog state for prepared_chat

    for ex in gt:
        q = ex.get("query", "")

        if args.runner == "prepared_chat":
            out = runner(q, state)
            # ✅ state'yi önce güncelle
            if isinstance(out, dict) and out.get("state") is not None:
                state = out["state"]
        else:
            out = runner(q)

        if isinstance(out, dict):
            ans = out.get("answer", "")
            retrieved = safe_list_or_none(out.get("retrieved_doc_ids"))
        else:
            ans = str(out)
            retrieved = None

        rel = safe_list(ex.get("relevant_doc_ids"))
        ref = ex.get("expected_answer", "") or ""
        qid = ex.get("qid", "")
        qtype = ex.get("query_type")

        # ✅ Debug sadece list_filter için ve güvenli şekilde
        if args.debug_list_filter and qtype == "list_filter":
            print(f"[DBG list_filter] q= {q}")
            print(f"[DBG list_filter] retrieved= {retrieved or []}")
            print(f"[DBG list_filter] gold= {rel}")

        # Retrieval metrics
        if retrieved is None:
            r_at_5 = p_at_5 = mrr_v = ndcg5 = None
            retrieved_for_store: List[str] = []
        else:
            r_at_5 = recall_at_k(retrieved, rel, 5)
            p_at_5 = precision_at_k(retrieved, rel, 5)
            mrr_v = mrr(retrieved, rel)
            ndcg5 = ndcg_at_k(retrieved, rel, 5)
            retrieved_for_store = retrieved

        rouge = rouge_l_f1(ans, ref)
        bleu_v = bleu(ans, ref)
        meteor_v = meteor(ans, ref)
        bert_v = bertscore_f1(ans, ref, lang=args.lang)

        faith = faithfulness_score(ex, ans)

        human_row = human.get(qid, {})
        def to_float(x):
            try:
                return float(x)
            except Exception:
                return None

        results.append({
            "qid": qid,
            "query_type": qtype,
            "query": q,
            "answer": ans,
            "expected_answer": ref,
            "retrieved_doc_ids": retrieved_for_store,
            "relevant_doc_ids": rel,
            "metrics": {
                "recall@5": r_at_5,
                "precision@5": p_at_5,
                "mrr": mrr_v,
                "ndcg@5": ndcg5,
                "rougeL_f1": rouge,
                "bleu": bleu_v,
                "meteor": meteor_v,
                "bertscore_f1": bert_v,
                "faithfulness_basic": faith,
            },
            "human": {
                "relevance_1_5": to_float(human_row.get("relevance_1_5")),
                "faithfulness_1_5": to_float(human_row.get("faithfulness_1_5")),
                "helpfulness_1_5": to_float(human_row.get("helpfulness_1_5")),
                "notes": human_row.get("notes", ""),
            } if human_row else {},
        })

    with open(args.out, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def avg(vals: List[Optional[float]]) -> Optional[float]:
        xs = [v for v in vals if isinstance(v, (int, float))]
        if not xs:
            return None
        return sum(xs) / len(xs)

    allm = [r["metrics"] for r in results]
    summary = {
        "n": len(results),
        "deps": {"rouge_score": _HAS_ROUGE, "nltk": _HAS_NLTK, "bert_score": _HAS_BERTSCORE},
        "avg": {
            "rougeL_f1": avg([m.get("rougeL_f1") for m in allm]),
            "bleu": avg([m.get("bleu") for m in allm]),
            "meteor": avg([m.get("meteor") for m in allm]),
            "bertscore_f1": avg([m.get("bertscore_f1") for m in allm]),
            "faithfulness_basic": avg([m.get("faithfulness_basic") for m in allm]),
            "recall@5": avg([m.get("recall@5") for m in allm]),
            "precision@5": avg([m.get("precision@5") for m in allm]),
            "mrr": avg([m.get("mrr") for m in allm]),
            "ndcg@5": avg([m.get("ndcg@5") for m in allm]),
        }
    }

    by_type = {}
    for r in results:
        t = r.get("query_type") or "unknown"
        by_type.setdefault(t, []).append(r["metrics"])
    summary["by_type"] = {
        t: {
            "n": len(ms),
            "rougeL_f1": avg([m.get("rougeL_f1") for m in ms]),
            "faithfulness_basic": avg([m.get("faithfulness_basic") for m in ms]),
            "recall@5": avg([m.get("recall@5") for m in ms]),
            "mrr": avg([m.get("mrr") for m in ms]),
        }
        for t, ms in by_type.items()
    }

    print("=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
