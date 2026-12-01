import argparse
import os

import bm25s
import Stemmer

from utils import DATA_DIR, OUT_DIR, TOP_K, clean, item_text, load_json, recall_at_k, set_seed, write_submission


def query_text(inst):
    return clean(" ".join(r["text"] for r in inst["reviews"]))


def build_index(catalog, stemmer, train=()):
    reviews = {t["item_id"]: query_text(t) for t in train}
    texts = [item_text(c) + " " + reviews.get(c["item_id"], "") for c in catalog]
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer))
    return retriever


def retrieve(retriever, stemmer, ids, queries, k, exclude=frozenset()):
    tokens = bm25s.tokenize([query_text(q) for q in queries], stopwords="en", stemmer=stemmer)
    docs, _ = retriever.retrieve(tokens, k=200 if exclude else k)
    return {q["query_id"]: [ids[d] for d in row if ids[d] not in exclude][:k] for q, row in zip(queries, docs)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(OUT_DIR, "bm25.csv"))
    p.add_argument("--exclude_train", action="store_true")
    p.add_argument("--add_reviews", action="store_true")
    args = p.parse_args()

    set_seed(42)
    catalog = load_json(os.path.join(DATA_DIR, "catalog.json"))
    ids = [c["item_id"] for c in catalog]
    stemmer = Stemmer.Stemmer("english")
    split_train = load_json(os.path.join(DATA_DIR, "split_train.json"))
    train = load_json(os.path.join(DATA_DIR, "train_gold.json"))

    retriever = build_index(catalog, stemmer, split_train if args.add_reviews else ())
    valid = load_json(os.path.join(DATA_DIR, "split_valid.json"))
    excl = {t["item_id"] for t in split_train} if args.exclude_train else frozenset()
    preds = retrieve(retriever, stemmer, ids, valid, TOP_K, excl)
    print(f"valid Recall@10: {recall_at_k(preds, {v['query_id']: v['item_id'] for v in valid}):.4f}")

    if args.add_reviews:
        retriever = build_index(catalog, stemmer, train)
    test = load_json(os.path.join(DATA_DIR, "test_queries.json"))
    excl = {t["item_id"] for t in train} if args.exclude_train else frozenset()
    write_submission(retrieve(retriever, stemmer, ids, test, TOP_K, excl), test, args.out)
    print(f"saved {args.out}")
