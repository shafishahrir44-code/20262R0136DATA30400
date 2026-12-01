import argparse
import os
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from bm25 import query_text
from dense import DEVICE
from retrieval import BM25, candidates, embed_items, load_encoder, rerank_scores
from utils import DATA_DIR, item_text, limit_data, load_json, set_seed


def recall10(model, tok, valid, cands, texts, idx, max_len):
    model.eval()
    s = rerank_scores(model, tok, valid, cands, texts, max_len)
    model.train()
    top = [[c[j] for j in row] for c, row in zip(cands, s.topk(10, dim=1).indices.tolist())]
    return sum(idx[v["item_id"]] in row for v, row in zip(valid, top)) / len(valid)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="checkpoints/biencoder")
    p.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--out", default="checkpoints/reranker")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--group", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--n_cand", type=int, default=50)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    set_seed(42)
    catalog = load_json(os.path.join(DATA_DIR, "catalog.json"))
    train = load_json(os.path.join(DATA_DIR, "split_train.json"))
    valid = load_json(os.path.join(DATA_DIR, "split_valid.json"))
    if args.limit:
        catalog, (train, valid) = limit_data(catalog, [train, valid], args.limit)
    idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    texts = [item_text(c) for c in catalog]

    enc, etok = load_encoder(args.encoder)
    i_emb = embed_items(enc, etok, catalog)
    bm25 = BM25(catalog)
    c_train = candidates(enc, etok, i_emb, bm25, train, args.n_cand)[2]
    c_valid = candidates(enc, etok, i_emb, bm25, valid, args.n_cand)[2]
    del enc
    negs = [[j for j in c if j != idx[t["item_id"]]] for t, c in zip(train, c_train)]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(train) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(42)
    labels = torch.zeros(args.bs, dtype=torch.long, device=DEVICE)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        for b in tqdm(range(0, len(order) - args.bs + 1, args.bs)):
            qs, ds = [], []
            for i in order[b:b + args.bs]:
                group = [idx[train[i]["item_id"]]] + rng.sample(negs[i], args.group - 1)
                qs += [query_text(train[i])] * args.group
                ds += [texts[j] for j in group]
            x = tok(qs, ds, padding=True, truncation="longest_first", max_length=args.max_len, return_tensors="pt").to(DEVICE)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                logits = model(**x).logits.view(args.bs, args.group).float()
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
        r = recall10(model, tok, valid, c_valid, texts, idx, args.max_len)
        print(f"epoch {ep} loss {loss.item():.4f} valid Recall@10: {r:.4f}")
        if r > best:
            best = r
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
