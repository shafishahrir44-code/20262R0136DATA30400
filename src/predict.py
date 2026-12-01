import argparse
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dense import DEVICE
from retrieval import BM25, candidates, embed_items, embed_queries, load_encoder, rerank_scores, topk
from utils import DATA_DIR, OUT_DIR, TOP_K, item_text, limit_data, load_json, recall_at_k, set_seed, write_submission


def to_preds(queries, ranked, ids):
    return {q["query_id"]: [ids[j] for j in row[:TOP_K]] for q, row in zip(queries, ranked)}


def fuse(cands, ce, rev_s, rev_i, rev_items, w, tau):
    out = []
    p_meta = ce.softmax(1).tolist()
    p_rev = (rev_s / tau).softmax(1).tolist()
    for c, pm, ri, pr in zip(cands, p_meta, rev_i.tolist(), p_rev):
        s = dict(zip(c, pm))
        for j, p in zip(ri, pr):
            s[rev_items[j]] = s.get(rev_items[j], 0.0) + w * p
        out.append(sorted(s, key=s.get, reverse=True))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="checkpoints/biencoder")
    p.add_argument("--reranker", default="checkpoints/reranker")
    p.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    p.add_argument("--final_w", type=float)
    p.add_argument("--student_id", default="2024320364")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--n_cand", type=int, default=50)
    p.add_argument("--n_rev", type=int, default=20)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    set_seed(42)
    catalog = load_json(os.path.join(DATA_DIR, "catalog.json"))
    train = load_json(os.path.join(DATA_DIR, "train_gold.json"))
    valid = load_json(os.path.join(DATA_DIR, "split_valid.json"))
    test = load_json(os.path.join(DATA_DIR, "test_queries.json"))
    if args.limit:
        catalog, (train, valid, test) = limit_data(catalog, [train, valid, test], args.limit)
    ids = [c["item_id"] for c in catalog]
    idx = {i: j for j, i in enumerate(ids)}
    texts = [item_text(c) for c in catalog]
    gold = {v["query_id"]: v["item_id"] for v in valid}
    valid_items = set(gold.values())

    enc, etok = load_encoder(args.encoder)
    i_emb = embed_items(enc, etok, catalog)
    bm25 = BM25(catalog)
    q_v, d_v, c_v = candidates(enc, etok, i_emb, bm25, valid, args.n_cand)
    q_t, d_t, c_t = candidates(enc, etok, i_emb, bm25, test, args.n_cand)
    r_emb = embed_queries(enc, etok, train)
    rev_items = [idx[t["item_id"]] for t in train]
    rows_v = torch.tensor([j for j, t in enumerate(train) if t["item_id"] not in valid_items])
    rs_v, ri_v = topk(q_v, r_emb[rows_v], args.n_rev)
    rev_items_v = [rev_items[j] for j in rows_v.tolist()]
    rs_t, ri_t = topk(q_t, r_emb, args.n_rev)
    del enc

    tok = AutoTokenizer.from_pretrained(args.reranker)
    ce = AutoModelForSequenceClassification.from_pretrained(args.reranker).to(DEVICE).eval()
    s_v = rerank_scores(ce, tok, valid, c_v, texts, args.max_len)
    s_t = rerank_scores(ce, tok, test, c_t, texts, args.max_len)
    ce_v = [[c[j] for j in row] for c, row in zip(c_v, s_v.argsort(1, descending=True).tolist())]
    ce_t = [[c[j] for j in row] for c, row in zip(c_t, s_t.argsort(1, descending=True).tolist())]

    print(f"ft_dense valid Recall@10: {recall_at_k(to_preds(valid, d_v, ids), gold):.4f}")
    print(f"hybrid valid Recall@10: {recall_at_k(to_preds(valid, c_v, ids), gold):.4f}")
    print(f"hybrid valid Recall@{args.n_cand}: {recall_at_k({q['query_id']: [ids[j] for j in c] for q, c in zip(valid, c_v)}, gold, args.n_cand):.4f}")
    print(f"rerank valid Recall@10: {recall_at_k(to_preds(valid, ce_v, ids), gold):.4f}")
    write_submission(to_preds(test, d_t, ids), test, os.path.join(OUT_DIR, "ft_dense.csv"))
    write_submission(to_preds(test, ce_t, ids), test, os.path.join(OUT_DIR, "rerank.csv"))

    for w in args.weights + ([args.final_w] if args.final_w is not None else []):
        v = fuse(c_v, s_v, rs_v, ri_v, rev_items_v, w, args.tau)
        print(f"final w={w} valid Recall@10: {recall_at_k(to_preds(valid, v, ids), gold):.4f}")
        t = to_preds(test, fuse(c_t, s_t, rs_t, ri_t, rev_items, w, args.tau), ids)
        write_submission(t, test, os.path.join(OUT_DIR, f"final_w{w}.csv"))
        if w == args.final_w:
            write_submission(t, test, os.path.join(OUT_DIR, f"{args.student_id}_final.csv"))
    print("done")
