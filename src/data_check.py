import os
from collections import Counter

from utils import DATA_DIR, load_json

if __name__ == "__main__":
    catalog = load_json(os.path.join(DATA_DIR, "catalog.json"))
    train = load_json(os.path.join(DATA_DIR, "train_gold.json"))
    test = load_json(os.path.join(DATA_DIR, "test_queries.json"))
    with open(os.path.join(DATA_DIR, "category_taxonomy.txt"), encoding="utf-8") as f:
        taxonomy = [l.strip() for l in f if l.strip()]

    print("catalog:", type(catalog).__name__, len(catalog))
    print("train:", len(train), "test:", len(test), "taxonomy:", len(taxonomy))
    cat0 = catalog[0] if isinstance(catalog, list) else next(iter(catalog.items()))
    print("catalog example:", str(cat0)[:600])
    print("train example:", str(train[0])[:600])
    print("test example:", str(test[0])[:400])

    train_items = [t["item_id"] for t in train]
    c = Counter(train_items)
    print("unique train items:", len(c), "| max repeats:", max(c.values()))
    print("train+test instances vs catalog:", len(train) + len(test), "/", len(catalog))
    print("top categories:", Counter(t["category_path"] for t in train).most_common(5))
