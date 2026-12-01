import argparse
import os

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from utils import DATA_DIR, OUT_DIR, TOP_K, clean, item_text, load_json, recall_at_k, set_seed, write_submission

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def encode(model, tok, texts, max_len, bs):
    out = []
    for i in tqdm(range(0, len(texts), bs)):
        x = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            h = model(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
        out.append(((h * m).sum(1) / m.sum(1)).float().cpu())
    return torch.cat(out)


def encode_queries(model, tok, queries, max_len, bs):
    texts = [clean(r["text"]) for q in queries for r in q["reviews"]]
    e = encode(model, tok, texts, max_len, bs)
    return e.view(len(queries), -1, e.size(-1)).mean(1)


def search(q_emb, i_emb, ids, queries, k):
    top = (q_emb.to(DEVICE) @ i_emb.to(DEVICE).T).topk(k, dim=1).indices.cpu().tolist()
    return {q["query_id"]: [ids[j] for j in row] for q, row in zip(queries, top)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/contriever-msmarco")
    p.add_argument("--out", default=os.path.join(OUT_DIR, "dense.csv"))
    p.add_argument("--item_len", type=int, default=256)
    p.add_argument("--review_len", type=int, default=256)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    set_seed(42)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(DEVICE).eval()

    catalog = load_json(os.path.join(DATA_DIR, "catalog.json"))
    valid = load_json(os.path.join(DATA_DIR, "split_valid.json"))
    test = load_json(os.path.join(DATA_DIR, "test_queries.json"))
    if args.limit:
        valid, test = valid[:args.limit], test[:args.limit]
        keep = {v["item_id"] for v in valid}
        catalog = [c for c in catalog if c["item_id"] in keep] + [c for c in catalog if c["item_id"] not in keep][:args.limit * 10]

    ids = [c["item_id"] for c in catalog]
    i_emb = encode(model, tok, [item_text(c) for c in catalog], args.item_len, args.bs)

    preds = search(encode_queries(model, tok, valid, args.review_len, args.bs), i_emb, ids, valid, TOP_K)
    print(f"valid Recall@10: {recall_at_k(preds, {v['query_id']: v['item_id'] for v in valid}):.4f}")

    preds = search(encode_queries(model, tok, test, args.review_len, args.bs), i_emb, ids, test, TOP_K)
    write_submission(preds, test, args.out)
    print(f"saved {args.out}")
