
import argparse, json, re
from pathlib import Path
from difflib import get_close_matches

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s&'-]", "", s)
    return s

def extract_hotel_from_context(ctx: str) -> str | None:
    m = re.search(r"Otel Adı:\s*(.+)", ctx or "")
    if m:
        return m.group(1).strip()
    return None

def extract_hotel_from_instruction(q: str) -> str | None:
    q = (q or "").strip()
    # "X hakkında", "X puanı", "X adresi" gibi
    patterns = [
        r"^(.+?)\s+hakkında",
        r"^(.+?)\s+puan[ıi]",
        r"^(.+?)\s+adres",
        r"^(.+?)\s+web",
        r"^(.+?)\s+otel",   # "maxx royal otel" gibi
    ]
    for p in patterns:
        m = re.search(p, q, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip(" ?!.")
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--in-train", default="hotel_training_data_with_gold.json")
    ap.add_argument("--out-train", default="hotel_training_data_with_gold_v2.json")
    ap.add_argument("--out-eval", default="ground_truth_eval_v2.jsonl")
    args = ap.parse_args()

    prepared = Path(args.prepared_dir)
    train_path = prepared / args.in_train
    name_map_path = prepared / "hotel_name_to_doc_ids.json"

    train = load_json(train_path)
    name_map = load_json(name_map_path)  # {normalized_name: [doc_id,...]}

    unresolved = []
    skipped_eval = 0
    fixed = 0

    eval_rows = []

    name_keys = list(name_map.keys())

    for i, ex in enumerate(train):
        q = ex.get("instruction", "") or ex.get("question", "")
        ctx = ex.get("context", "")

        # 1) Non-hotel / context yok => retriever GT yok
        if not (ctx or "").strip():
            ex["gold_doc_ids"] = []
            ex["skip_retrieval_eval"] = True
            ex["task_type"] = "non_hotel"
            skipped_eval += 1
            continue

        # 2) Zaten gold varsa bırak
        gold = ex.get("gold_doc_ids")
        if isinstance(gold, list) and len(gold) > 0:
            # eval'e yaz
            eval_rows.append({
                "id": i,
                "question": q,
                "gold_doc_ids": gold,
                "gold_answer": ex.get("output", "")
            })
            continue

        # 3) Context’ten otel adını çek, name_map ile eşle
        hotel = extract_hotel_from_context(ctx) or extract_hotel_from_instruction(q)
        if hotel:
            key = norm(hotel)
            if key in name_map:
                ex["gold_doc_ids"] = name_map[key]
                fixed += 1
                eval_rows.append({
                    "id": i,
                    "question": q,
                    "gold_doc_ids": ex["gold_doc_ids"],
                    "gold_answer": ex.get("output", "")
                })
                continue

            # fuzzy fallback (difflib)
            close = get_close_matches(key, name_keys, n=1, cutoff=0.86)
            if close:
                ex["gold_doc_ids"] = name_map[close[0]]
                ex["gold_doc_ids_fuzzy"] = close[0]
                fixed += 1
                eval_rows.append({
                    "id": i,
                    "question": q,
                    "gold_doc_ids": ex["gold_doc_ids"],
                    "gold_answer": ex.get("output", "")
                })
                continue

        # 4) context var ama eşleşmedi => gerçekten unresolved
        ex["gold_doc_ids"] = []
        ex["skip_retrieval_eval"] = True
        ex["task_type"] = "unresolved_hotel"
        unresolved.append(i)

    out_train = prepared / args.out_train
    out_eval = prepared / args.out_eval

    write_json(out_train, train)
    write_jsonl(out_eval, eval_rows)

    print(f"[OK] wrote: {out_train}")
    print(f"[OK] wrote: {out_eval}")
    print(f"[SUMMARY] fixed={fixed}, skipped_eval={skipped_eval}, unresolved={len(unresolved)}")
    if unresolved:
        print("[UNRESOLVED idx]", unresolved)

if __name__ == "__main__":
    main()

