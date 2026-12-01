import bm25s
import Stemmer
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25 import query_text
from dense import DEVICE, encode, encode_queries
from utils import item_text


def load_encoder(path):
    return AutoModel.from_pretrained(path).to(DEVICE).eval(), AutoTokenizer.from_pretrained(path)


def embed_items(model, tok, catalog):
    return F.normalize(encode(model, tok, [item_text(c) for c in catalog], 256, 128), dim=-1)


def embed_queries(model, tok, queries):
    return F.normalize(encode_queries(model, tok, queries, 128, 128), dim=-1)


@torch.no_grad()
def topk(q, d, k, chunk=4096):
    d = d.to(DEVICE)
    s, i = zip(*[(q[j:j + chunk].to(DEVICE) @ d.T).topk(k, dim=1) for j in range(0, len(q), chunk)])
    return torch.cat(s).cpu(), torch.cat(i).cpu()


class BM25:
    def __init__(self, catalog):
        self.stemmer = Stemmer.Stemmer("english")
        self.r = bm25s.BM25()
        self.r.index(bm25s.tokenize([item_text(c) for c in catalog], stopwords="en", stemmer=self.stemmer))

    def topk(self, queries, k):
        docs, _ = self.r.retrieve(bm25s.tokenize([query_text(q) for q in queries], stopwords="en", stemmer=self.stemmer), k=k)
        return docs.tolist()


def rrf(rank_lists, k, c=60):
    out = []
    for lists in zip(*rank_lists):
        s = {}
        for lst in lists:
            for r, i in enumerate(lst):
                s[i] = s.get(i, 0) + 1 / (c + r + 1)
        out.append(sorted(s, key=s.get, reverse=True)[:k])
    return out


def candidates(model, tok, i_emb, bm25, queries, k):
    q = embed_queries(model, tok, queries)
    dense = topk(q, i_emb, 100)[1].tolist()
    return q, dense, rrf([dense, bm25.topk(queries, 100)], k)


@torch.no_grad()
def rerank_scores(model, tok, queries, cands, texts, max_len, bs=256):
    pairs = [(query_text(q), texts[j]) for q, c in zip(queries, cands) for j in c]
    out = []
    for i in tqdm(range(0, len(pairs), bs)):
        a, b = zip(*pairs[i:i + bs])
        x = tok(list(a), list(b), padding=True, truncation="longest_first", max_length=max_len, return_tensors="pt").to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            out.append(model(**x).logits.squeeze(-1).float().cpu())
    return torch.cat(out).view(len(queries), -1)
