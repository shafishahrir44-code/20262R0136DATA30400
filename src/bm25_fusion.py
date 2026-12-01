import argparse
import os
from collections import defaultdict

import bm25s
import Stemmer

from bm25 import query_text
from utils import DATA_DIR, OUT_DIR, TOP_K, item_text, load_json, recall_at_k, set_seed, write_submission

N_CAND = 200


def index(texts, stemmer):
    r = bm25s.BM25()
    r.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer))
    return r


def search(retriever, ids, q_tokens):
    docs, scores = retriever.retrieve(q_tokens, k=min(N_CAND, len(ids)))
    return [{ids[d]: s / (row_s[0] or 1) for d, s in zip(row_d, row_s)} for row_d, row_s in zip(docs, scores)]


def fuse(meta, rev, queries, w):
    preds = {}
    for q, m, r in zip(queries, meta, rev):
        s = defaultdict(float, m)
        for i, v in r.items():
            s[i] += w * v
        preds[q["query_id"]] = sorted(s, key=s.get, reverse=True)[:TOP_K]
    return preds


def run(catalog, train, queries, stemmer):
    meta = index([item_text(c) for c in catalog], stemmer)
    rev = index([query_text(t) for t in train], stemmer)
    q_tokens = bm25s.tokenize([query_text(q) for q in queries], stopwords="en", stemmer=stemmer)
    return search(meta, [c["item_id"] for c in catalog], q_tokens), search(rev, [t["item_id"] for t in train], q_tokens)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    args = p.parse_args()

    set_seed(42)
    stemmer = Stemmer.Stemmer("english")
    catalog = load_json(os.path.join(DATA_DIR, "catalog.json"))

    valid = load_json(os.path.join(DATA_DIR, "split_valid.json"))
    gold = {v["query_id"]: v["item_id"] for v in valid}
    meta, rev = run(catalog, load_json(os.path.join(DATA_DIR, "split_train.json")), valid, stemmer)
    for w in args.weights:
        print(f"w={w} valid Recall@10: {recall_at_k(fuse(meta, rev, valid, w), gold):.4f}")

    test = load_json(os.path.join(DATA_DIR, "test_queries.json"))
    meta, rev = run(catalog, load_json(os.path.join(DATA_DIR, "train_gold.json")), test, stemmer)
    for w in args.weights:
        out = os.path.join(OUT_DIR, f"bm25_fusion_w{w}.csv")
        write_submission(fuse(meta, rev, test, w), test, out)
        print(f"saved {out}")
