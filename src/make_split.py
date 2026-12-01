import os
import random

from utils import DATA_DIR, load_json, save_json, set_seed

N_VALID = 2000

if __name__ == "__main__":
    set_seed(42)
    train = load_json(os.path.join(DATA_DIR, "train_gold.json"))
    idx = list(range(len(train)))
    random.Random(42).shuffle(idx)
    valid = [train[i] for i in idx[:N_VALID]]
    trn = [train[i] for i in idx[N_VALID:]]
    save_json(trn, os.path.join(DATA_DIR, "split_train.json"))
    save_json(valid, os.path.join(DATA_DIR, "split_valid.json"))
    print(f"train={len(trn)} valid={len(valid)}")
