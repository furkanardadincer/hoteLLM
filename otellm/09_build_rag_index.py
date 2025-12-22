# otellm/09_build_rag_index.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--use-gpu", action="store_true")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    import faiss

    prepared = Path(args.prepared_dir)
    kb_path = prepared / "hotel_kb_rag.jsonl"
    out_dir = prepared / "rag_retriever" / args.embed_model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = []
    with kb_path.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs.append(d)

    model = SentenceTransformer(args.embed_model)
    # E5 için önerilen prefix
    passages = [f"passage: {d['doc_text']}" for d in docs]
    emb = model.encode(passages, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)

    if args.use_gpu:
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            print("[INFO] FAISS on GPU")
        except Exception as e:
            print(f"[WARN] GPU faiss failed, using CPU. err={e}")

    index.add(emb)

    # save cpu index
    if args.use_gpu:
        index_cpu = faiss.index_gpu_to_cpu(index)
    else:
        index_cpu = index

    faiss.write_index(index_cpu, str(out_dir / "index.faiss"))
    (out_dir / "doc_ids.json").write_text(
        json.dumps([d["doc_id"] for d in docs], ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"[OK] index: {out_dir / 'index.faiss'} (docs={len(docs)}, dim={dim})")
    print(f"[OK] doc_ids: {out_dir / 'doc_ids.json'}")

if __name__ == "__main__":
    main()
