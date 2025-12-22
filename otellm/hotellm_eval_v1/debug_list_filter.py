# -*- coding: utf-8 -*-
import json
import importlib.util
import sys

GT = "ground_truth.jsonl"
KB = "/mnt/c/Users/user/dev/hoteLLM/prepared/hotel_kb_v2.jsonl"
CHAT_PY = "/mnt/c/Users/user/dev/hoteLLM/otellm/11_rag_chat_test_prepared_v10_11.py"

def load_module(path, name="prepared_chat_mod_v10_11"):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load spec for: {path}")

    mod = importlib.util.module_from_spec(spec)

    # ✅ CRITICAL FIX: dataclass/typing bunu bekliyor
    sys.modules[spec.name] = mod

    spec.loader.exec_module(mod)
    return mod

def main():
    mod = load_module(CHAT_PY)

    docs = mod.load_kb_jsonl(KB)
    chat = mod.PreparedHotelChat(docs)
    state = mod.SessionState(last_page_size=5)

    rows = []
    with open(GT, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("query_type") == "list_filter":
                rows.append(obj)

    print("FOUND:", len(rows))
    for r in rows:
        q = r["query"]
        gold = r.get("relevant_doc_ids") or []
        ans = chat.answer(q, state)
        got = state.last_retrieved_doc_ids[:5]

        hits = [x for x in got if x in set(gold)]
        print("\n==============================")
        print("qid:", r.get("qid"))
        print("q  :", q)
        print("got :", got)
        print("hit :", hits)
        print("gold(sample):", gold[:10])
        # print("ans:\n", ans)

if __name__ == "__main__":
    main()
