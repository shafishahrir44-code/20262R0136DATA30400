import argparse
import csv
import os
import re

import bm25s
import Stemmer

from utils import DATA_DIR, OUT_DIR, load_json, recall_at_k, set_seed

TOP_K = 10


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\[\[VIDEOID:[^\]]*\]\]", " ", text)
    return text


def item_text(item):
    return clean(" ".join(item.get(f) or "" for f in ("title", "store", "features", "description")))


def query_text(inst):
    return clean(" ".join(r["text"] for r in inst["reviews"]))


def retrieve(retriever, stemmer, ids, queries, k):
    tokens = bm25s.tokenize([query_text(q) for q in queries], stopwords="en", stemmer=stemmer)
    docs, _ = retriever.retrieve(tokens, k=k)
    return {q["query_id"]: [ids[d] for d in row] for q, row in zip(queries, docs)}


def write_submission(preds, queries, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)])
        for q in queries:
            w.writerow([q["query_id"]] + preds[q["query_id"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(OUT_DIR, "bm25.csv"))
    args = p.parse_args()

    set_seed(42)
    catalog = load_json(os.path.join(DATA_DIR, "catalog.json"))
    ids = [c["item_id"] for c in catalog]
    stemmer = Stemmer.Stemmer("english")
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize([item_text(c) for c in catalog], stopwords="en", stemmer=stemmer))

    valid = load_json(os.path.join(DATA_DIR, "split_valid.json"))
    preds = retrieve(retriever, stemmer, ids, valid, TOP_K)
    print(f"valid Recall@10: {recall_at_k(preds, {v['query_id']: v['item_id'] for v in valid}):.4f}")

    test = load_json(os.path.join(DATA_DIR, "test_queries.json"))
    write_submission(retrieve(retriever, stemmer, ids, test, TOP_K), test, args.out)
    print(f"saved {args.out}")
