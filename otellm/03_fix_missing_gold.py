import json
import re
import os
from pathlib import Path
from difflib import SequenceMatcher

URL_D_ID_RE = re.compile(r"-d(\d+)-Reviews-", re.IGNORECASE)
URL_D_ID_RE2 = re.compile(r"Hotel_Review.*-d(\d+)-Reviews", re.IGNORECASE)
HOTEL_NAME_RE = re.compile(r"^Otel Adı:\s*(.+?)\s*$", re.MULTILINE)

def normalize(s: str) -> str:
    s = (s or "").lower().strip()
    s = s.replace("ı", "i").replace("İ", "i")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def best_fuzzy_match(name: str, candidates: list[str]) -> tuple[str | None, float]:
    n = normalize(name)
    best = (None, 0.0)
    for c in candidates:
        score = SequenceMatcher(None, n, normalize(c)).ratio()
        if score > best[1]:
            best = (c, score)
    return best

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_jsonl(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items

def save_jsonl(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

def main():
    ROOT = Path(os.environ.get("HOTELLM_ROOT", Path.cwd()))
    PREP = ROOT / "prepared"

    train_gold_path = PREP / "hotel_training_data_with_gold.json"
    name_map_path   = PREP / "hotel_name_to_doc_ids.json"
    gt_eval_path    = PREP / "ground_truth_eval.jsonl"

    train = load_json(train_gold_path)
    name_map = load_json(name_map_path)  # {normalized_name: [doc_ids]}
    # name_map keyleri zaten normalize edilmiş olabilir; yine de candidates çıkaralım:
    candidates = list(name_map.keys())

    # Eksikleri bul
    missing_idx = [i for i, ex in enumerate(train) if not ex.get("gold_doc_ids")]
    print(f"[INFO] Missing gold count: {len(missing_idx)}")
    if not missing_idx:
        print("[OK] Eksik yok.")
        return

    manual_overrides = {}  # {"<training_index>": ["doc_id"]}

    fixed = 0
    for i in missing_idx:
        ex = train[i]
        ctx = ex.get("context", "") or ""
        instr = ex.get("instruction", "") or ""

        # 1) URL’den doc_id yakala
        doc_id = None
        m = URL_D_ID_RE.search(ctx) or URL_D_ID_RE2.search(ctx)
        if m:
            doc_id = m.group(1)

        # 2) Otel Adı satırından fuzzy
        if not doc_id:
            m2 = HOTEL_NAME_RE.search(ctx)
            if m2:
                raw_name = m2.group(1).strip()
                # name_map keyleri normalize ise:
                n = normalize(raw_name)
                if n in name_map and name_map[n]:
                    doc_id = name_map[n][0]
                else:
                    cand, score = best_fuzzy_match(raw_name, candidates)
                    if cand and score >= 0.92:  # eşiği gerekirse 0.90 yap
                        doc_id = name_map[cand][0]
                    else:
                        # Son çare: instruction içinde “X oteli” benzeri
                        cand2, score2 = best_fuzzy_match(instr, candidates)
                        if cand2 and score2 >= 0.92:
                            doc_id = name_map[cand2][0]

        if doc_id:
            ex["gold_doc_ids"] = [str(doc_id)]
            fixed += 1
            print(f"[FIX] idx={i} -> doc_id={doc_id}")
        else:
            print(f"[MISS] idx={i} | instruction={instr[:80]!r}")
            manual_overrides[str(i)] = []

    save_json(PREP / "manual_overrides.json", manual_overrides)
    save_json(train_gold_path, train)

    # ground_truth_eval.jsonl’i de güncelle
    if gt_eval_path.exists():
        gt = load_jsonl(gt_eval_path)
        # Bizim ground_truth_eval satırları train ile aynı sıradaysa:
        # (senin generator’ün öyle yazdıysa) index bazlı patch uygularız.
        for i in missing_idx:
            if i < len(gt) and train[i].get("gold_doc_ids"):
                gt[i]["gold_doc_ids"] = train[i]["gold_doc_ids"]
        save_jsonl(gt_eval_path, gt)

    print(f"[DONE] fixed={fixed}, unresolved={len(missing_idx)-fixed}")
    print(f"[OUT] {train_gold_path}")
    print(f"[OUT] {PREP / 'manual_overrides.json'}")

if __name__ == "__main__":
    main()
