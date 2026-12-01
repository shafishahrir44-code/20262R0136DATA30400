import csv
import json
import os
import random
import re

import numpy as np

DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", "outputs")
TOP_K = 10


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\[\[VIDEOID:[^\]]*\]\]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def item_text(item):
    return clean(" ".join(item.get(f) or "" for f in ("title", "store", "features", "description")))


def write_submission(preds, queries, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)])
        for q in queries:
            w.writerow([q["query_id"]] + preds[q["query_id"]][:TOP_K])


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def limit_data(catalog, splits, n):
    splits = [s[:n] for s in splits]
    keep = {t["item_id"] for s in splits for t in s if "item_id" in t}
    rest = [c for c in catalog if c["item_id"] not in keep][:max(n * 10, 300)]
    return [c for c in catalog if c["item_id"] in keep] + rest, splits


def recall_at_k(preds: dict, gold: dict, k: int = 10) -> float:
    hits = sum(gold[q] in preds.get(q, [])[:k] for q in gold)
    return hits / len(gold)
