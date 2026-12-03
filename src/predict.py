import argparse
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dense import DEVICE
from retrieval import BM25, cand_scores, candidates, col_lse, dual_scores, embed_items, embed_queries, load_encoder, rerank_scores, topk
from utils import DATA_DIR, OUT_DIR, TOP_K, item_text, limit_data, load_json, recall_at_k, set_seed, write_submission


def to_preds(queries, ranked, ids):
    return {q["query_id"]: [ids[j] for j in row[:TOP_K]] for q, row in zip(queries, ranked)}


def keep(c, ex, k, n):
    r = [j for j in c if j not in ex][:k]
    if len(r) < k:
        r += [j for j in range(n) if j not in ex and j not in r][:k - len(r)]
    return r


def fuse(cands, pm, rev_s, rev_i, rev_items, w, tau):
    out = []
    p_meta = pm.tolist()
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
    p.add_argument("--exclude_train", action="store_true")
    p.add_argument("--rev_encoder", default="")
    p.add_argument("--dual", action="store_true")
    p.add_argument("--dual_cand", action="store_true")
    p.add_argument("--ce_dual", type=float, nargs="+", default=[0.0])
    p.add_argument("--dense_w", type=float, nargs="+", default=[0.0])
    args = p.parse_args()
    tag = ("x" if args.exclude_train else "") + ("r" if args.rev_encoder else "") + ("d" if args.dual else "") + ("c" if args.dual_cand else "")
    n = args.n_cand * 6 if args.exclude_train else args.n_cand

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
    ct = args.tau if args.dual_cand else 0.0
    q_v, d_v, c_v = candidates(enc, etok, i_emb, bm25, valid, n, ct)
    q_t, d_t, c_t = candidates(enc, etok, i_emb, bm25, test, n, ct)
    qd_v, qd_t = q_v, q_t
    if args.dual:
        dd_t = topk(q_t, i_emb, TOP_K, bias=args.tau * col_lse(q_t, i_emb, args.tau))[1].tolist()
        write_submission(to_preds(test, dd_t, ids), test, os.path.join(OUT_DIR, "ft_dense_d.csv"))
    if args.rev_encoder:
        del enc
        enc, etok = load_encoder(args.rev_encoder)
        q_v, q_t = embed_queries(enc, etok, valid), embed_queries(enc, etok, test)
    r_emb = embed_queries(enc, etok, train)
    del enc
    rev_items = [idx[t["item_id"]] for t in train]
    rows_v = torch.tensor([j for j, t in enumerate(train) if t["item_id"] not in valid_items])
    rs_v, ri_v = topk(q_v, r_emb[rows_v], args.n_rev)
    rev_items_v = [rev_items[j] for j in rows_v.tolist()]
    rs_t, ri_t = topk(q_t, r_emb, args.n_rev, bias=args.tau * col_lse(q_t, r_emb, args.tau) if args.dual else None)
    if args.exclude_train:
        ex_v, ex_t = set(rev_items_v), set(rev_items)
        c_v = [keep(c, ex_v, args.n_cand, len(ids)) for c in c_v]
        c_t = [keep(c, ex_t, args.n_cand, len(ids)) for c in c_t]
    ds_v = cand_scores(qd_v, i_emb, c_v, ct * col_lse(qd_v, i_emb, ct) if ct else None) / args.tau
    ds_t = cand_scores(qd_t, i_emb, c_t, ct * col_lse(qd_t, i_emb, ct) if ct else None) / args.tau

    tok = AutoTokenizer.from_pretrained(args.reranker)
    ce = AutoModelForSequenceClassification.from_pretrained(args.reranker).to(DEVICE).eval()
    s_v = rerank_scores(ce, tok, valid, c_v, texts, args.max_len)
    s_t = rerank_scores(ce, tok, test, c_t, texts, args.max_len)

    print(f"ft_dense valid Recall@10: {recall_at_k(to_preds(valid, d_v, ids), gold):.4f}")
    print(f"hybrid valid Recall@10: {recall_at_k(to_preds(valid, c_v, ids), gold):.4f}")
    print(f"hybrid valid Recall@{args.n_cand}: {recall_at_k({q['query_id']: [ids[j] for j in c] for q, c in zip(valid, c_v)}, gold, args.n_cand):.4f}")
    write_submission(to_preds(test, d_t, ids), test, os.path.join(OUT_DIR, "ft_dense_d.csv" if args.dual_cand else "ft_dense.csv"))
    write_submission(to_preds(test, [[rev_items[j] for j in r] for r in ri_t.tolist()], ids), test, os.path.join(OUT_DIR, f"review_only{tag}.csv"))

    for lam in args.ce_dual:
        e = f"e{lam}" if lam else ""
        sv = dual_scores(s_v, c_v, len(ids), lam) if lam else s_v
        st = dual_scores(s_t, c_t, len(ids), lam) if lam else s_t
        for dw in args.dense_w:
            nm = e + (f"v{dw}" if dw else "")
            pv = sv.softmax(1) + dw * ds_v.softmax(1)
            pt = st.softmax(1) + dw * ds_t.softmax(1)
            ce_v = [[c[j] for j in row] for c, row in zip(c_v, pv.argsort(1, descending=True).tolist())]
            ce_t = [[c[j] for j in row] for c, row in zip(c_t, pt.argsort(1, descending=True).tolist())]
            print(f"rerank{nm} valid Recall@10: {recall_at_k(to_preds(valid, ce_v, ids), gold):.4f}")
            write_submission(to_preds(test, ce_t, ids), test, os.path.join(OUT_DIR, f"rerank{tag}{nm}.csv"))
            for w in args.weights + ([args.final_w] if args.final_w is not None else []):
                v = fuse(c_v, pv, rs_v, ri_v, rev_items_v, w, args.tau)
                print(f"final{tag}{nm} w={w} valid Recall@10: {recall_at_k(to_preds(valid, v, ids), gold):.4f}")
                t = to_preds(test, fuse(c_t, pt, rs_t, ri_t, rev_items, w, args.tau), ids)
                write_submission(t, test, os.path.join(OUT_DIR, f"final{tag}{nm}_w{w}.csv"))
                if w == args.final_w:
                    write_submission(t, test, os.path.join(OUT_DIR, f"{args.student_id}_final.csv"))
    print("done")
