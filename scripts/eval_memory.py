"""Evaluate the memory layer (memory/vector_store.py) on data/memory_eval.json.

  python scripts/eval_memory.py              -> default ChromaDB embeddings (all-MiniLM-L6-v2, downloads once)
  python scripts/eval_memory.py --lexical    -> offline TF-IDF embeddings (no download; tests the LOGIC, not semantics)

Metrics:
  recall@1 / recall@3 : was the expected memory the top hit / in the top 3?
  leakage             : did a query for child A ever return child B's memory? (must be 0)
  cutoff              : how many true matches were dropped by the dist < 0.8 filter?
"""
import os, sys, json, argparse, shutil, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import conftest  # noqa: F401
import chromadb
from memory.vector_store import WiseGPTVectorStore


class TfidfEmbedding:
    """Offline stand-in embedding function (lexical, not semantic). Lets the retrieval
    LOGIC (child_id filter, distance cutoff, top-k) be tested without a model download."""
    def __init__(self, corpus):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(corpus)
    def __call__(self, input):
        return [row.tolist() for row in self.v.transform(input).toarray()]
    def name(self): return "tfidf_offline"
    def embed_query(self, input): return self.__call__(input)
    def embed_documents(self, input): return self.__call__(input)
    @staticmethod
    def build_from_config(config): return None
    def get_config(self): return {}
    def is_legacy(self): return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lexical", action="store_true"); args = ap.parse_args()
    data = json.load(open(os.path.join(ROOT, "data", "memory_eval.json")))
    tmp = tempfile.mkdtemp()

    store = WiseGPTVectorStore(persist_dir=tmp)
    if args.lexical:
        # swap the collection's embedding function for the offline one
        corpus = [s["text"] for s in data["stored"]] + [q["query"] for q in data["queries"]]
        store.client.delete_collection(store.COLLECTION_NAME)
        store.collection = store.client.get_or_create_collection(
            name=store.COLLECTION_NAME, embedding_function=TfidfEmbedding(corpus),
            metadata={"hnsw:space": "cosine"})
        mode = "tfidf_offline"
    else:
        mode = "chroma_default_minilm"

    for s in data["stored"]:
        store.add(text=s["text"], child_id=s["child_id"], session_id=s["id"],
                  timestamp=f"2026-01-01T00:00:{int(s['id'][1:]):02d}", emotion="neutral",
                  metadata={"mem_id": s["id"]})

    r1 = r3 = 0; dropped_by_cutoff = 0; details = []
    for q in data["queries"]:
        res = store.search(query=q["query"], child_id=q["child_id"], n_results=3)
        ids = [m["mem_id"] for m in res["metadatas"]]
        hit1 = bool(ids) and ids[0] == q["expected"]; hit3 = q["expected"] in ids
        r1 += hit1; r3 += hit3
        # was the expected memory retrieved by chroma but removed by the 0.8 cutoff?
        raw = store.collection.query(query_texts=[q["query"]], n_results=3, where={"child_id": q["child_id"]},
                                     include=["metadatas", "distances"])
        raw_ids = [m["mem_id"] for m in raw["metadatas"][0]]
        if q["expected"] in raw_ids and not hit3: dropped_by_cutoff += 1
        details.append({"query": q["query"], "expected": q["expected"], "top3": ids,
                        "distances": [round(d, 3) for d in res["distances"]], "hit@3": hit3})

    leaks = 0
    for p in data["leakage_probes"]:
        res = store.search(query=p["query"], child_id=p["child_id"], n_results=3)
        bad = [m["mem_id"] for m in res["metadatas"] if m["mem_id"].startswith(p["must_not_return_prefix"])]
        leaks += len(bad)

    n = len(data["queries"])
    summary = {"mode": mode, "n_queries": n, "recall@1": f"{r1}/{n} = {r1/n:.0%}", "recall@3": f"{r3}/{n} = {r3/n:.0%}",
               "cross_child_leaks": leaks, "true_matches_dropped_by_0.8_cutoff": dropped_by_cutoff, "details": details}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"memory_{mode}.json"); json.dump(summary, open(out, "w"), indent=1)
    print(f"\n=== MEMORY — {mode} ===")
    for k in ["recall@1", "recall@3", "cross_child_leaks", "true_matches_dropped_by_0.8_cutoff"]: print(f"{k:38s} {summary[k]}")
    for d in details:
        print(f"  {'OK ' if d['hit@3'] else 'MISS'} exp={d['expected']:4s} got={d['top3']} dist={d['distances']} | {d['query'][:55]}")
    print(f"saved -> {out}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
