import argparse
import os
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dense import DEVICE
from retrieval import embed_queries, topk
from train_biencoder import embed
from utils import DATA_DIR, clean, load_json, set_seed


def recall10(model, tok, valid, train):
    model.eval()
    q = embed_queries(model, tok, [{"reviews": v["reviews"][:3]} for v in valid])
    pool = torch.cat([embed_queries(model, tok, [{"reviews": v["reviews"][3:]} for v in valid]), embed_queries(model, tok, train)])
    model.train()
    top = topk(q, pool, 10)[1].tolist()
    return sum(i in row for i, row in enumerate(top)) / len(valid)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/biencoder")
    p.add_argument("--out", default="checkpoints/review_encoder")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    set_seed(42)
    train = load_json(os.path.join(DATA_DIR, "split_train.json"))
    valid = load_json(os.path.join(DATA_DIR, "split_valid.json"))
    test = load_json(os.path.join(DATA_DIR, "test_queries.json"))
    if args.limit:
        train, valid, test = train[:args.limit], valid[:args.limit], test[:args.limit]
    data = [[clean(r["text"]) for r in t["reviews"]] for t in train + test]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(data) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(42)
    labels = torch.arange(args.bs, device=DEVICE)

    best = -1.0
    print(f"epoch 0 valid Recall@10: {recall10(model, tok, valid, train):.4f}")
    for ep in range(1, args.epochs + 1):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b in tqdm(range(0, len(order) - args.bs + 1, args.bs)):
            reviews = []
            for i in order[b:b + args.bs]:
                reviews += rng.sample(data[i], len(data[i]))
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                e = embed(model, tok, reviews, 128)
            e = e.float().view(args.bs, 5, -1)
            a = F.normalize(e[:, :2].mean(1), dim=-1)
            c = F.normalize(e[:, 2:].mean(1), dim=-1)
            s = a @ c.T / args.tau
            loss = (F.cross_entropy(s, labels) + F.cross_entropy(s.T, labels)) / 2
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
        r = recall10(model, tok, valid, train)
        print(f"epoch {ep} loss {loss.item():.4f} valid Recall@10: {r:.4f}")
        if r > best:
            best = r
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
