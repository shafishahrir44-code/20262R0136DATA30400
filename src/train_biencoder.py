import argparse
import os
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dense import DEVICE
from retrieval import BM25, embed_items, embed_queries, topk
from utils import DATA_DIR, clean, item_text, limit_data, load_json, set_seed


def embed(model, tok, texts, max_len):
    x = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
    h = model(**x).last_hidden_state
    m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1)


def recall10(model, tok, catalog, valid, idx):
    model.eval()
    top = topk(embed_queries(model, tok, valid), embed_items(model, tok, catalog), 10)[1].tolist()
    model.train()
    return sum(idx[v["item_id"]] in row for v, row in zip(valid, top)) / len(valid)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/contriever-msmarco")
    p.add_argument("--out", default="checkpoints/biencoder")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--n_hard", type=int, default=30)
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

    hard = BM25(catalog).topk(train, args.n_hard + 1)
    hard = [[j for j in row if j != idx[t["item_id"]]][:args.n_hard] for t, row in zip(train, hard)]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(train) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(42)
    labels = torch.arange(args.bs, device=DEVICE)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        for b in tqdm(range(0, len(order) - args.bs + 1, args.bs)):
            batch = [train[i] for i in order[b:b + args.bs]]
            reviews = [clean(r["text"]) for t in batch for r in t["reviews"]]
            docs = [texts[idx[t["item_id"]]] for t in batch] + [texts[rng.choice(hard[i])] for i in order[b:b + args.bs]]
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                q = embed(model, tok, reviews, 128)
                d = embed(model, tok, docs, 256)
            q = F.normalize(q.float().view(args.bs, -1, q.size(-1)).mean(1), dim=-1)
            d = F.normalize(d.float(), dim=-1)
            loss = F.cross_entropy(q @ d.T / args.tau, labels)
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
        r = recall10(model, tok, catalog, valid, idx)
        print(f"epoch {ep} loss {loss.item():.4f} valid Recall@10: {r:.4f}")
        if r > best:
            best = r
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
